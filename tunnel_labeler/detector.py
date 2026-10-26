"""Grounding DINO proposals followed by SAM 2 image segmentation.

The two models run on every sampled image.  DINO owns category prediction;
SAM 2 refines geometry and never silently removes a DINO detection.  Heavy
dependencies are imported only when Detector is instantiated, so config and
environment commands do not allocate GPU memory.
"""
from __future__ import annotations

import contextlib
import gc
import math
import sys
from pathlib import Path


class Detector:
    def __init__(self, config: dict, class_specs: list[dict]):
        import numpy as np
        import torch
        from PIL import Image
        from pycocotools import mask as mask_utils
        from torchvision.ops import batched_nms, box_convert, nms
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.config = dict(config)
        self.classes = [dict(spec) for spec in class_specs]
        self.np, self.torch, self.Image = np, torch, Image
        self.mask_utils = mask_utils
        self.batched_nms, self.nms, self.box_convert = batched_nms, nms, box_convert
        self.device = torch.device(config.get("device", "cuda"))
        self.closed = False
        self.processor = self.model = self.predictor = None
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the annotation interpreter")
        self.threshold = float(config.get("box_threshold", 0.30))
        self.text_threshold = float(config.get("text_threshold", 0.25))
        self.nms_iou = float(config.get("nms_iou", 0.50))
        # Category-wise NMS keeps the existing threshold. A second, stricter
        # pass removes nearly identical boxes with conflicting class labels.
        self.duplicate_iou = float(config.get("duplicate_iou", 0.85))
        self.max_objects = int(config.get("max_objects", 50))
        self.min_mask_pixels = int(config.get("min_mask_pixels", 4))
        self.sam_batch_size = int(config.get("sam_batch_size", 8))
        self.box_source = config.get("box_source", "sam2")
        if self.box_source not in {"sam2", "dino"}:
            raise ValueError("box_source must be sam2 or dino")
        for key in ("threshold", "text_threshold", "nms_iou", "duplicate_iou"):
            value = getattr(self, key)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"Invalid {key}: {value}")
        if min(self.max_objects, self.min_mask_pixels, self.sam_batch_size) < 1:
            raise ValueError("Object, mask-pixel and SAM batch limits must be positive")
        if not self.classes:
            raise ValueError("At least one class is required")
        ids = [int(spec["id"]) for spec in self.classes]
        names = [str(spec["name"]).strip() for spec in self.classes]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names) or min(ids) < 0 or not all(names):
            raise ValueError("Class IDs and names must be unique and nonempty")

        repo = Path(config["sam2_repo"]).expanduser().resolve()
        checkpoint = Path(config["sam2_checkpoint"]).expanduser().resolve()
        model_dir = Path(config["dino_model"]).expanduser().resolve()
        if not (repo / "sam2" / "__init__.py").is_file():
            raise FileNotFoundError(f"SAM 2 source package is missing: {repo}")
        if not checkpoint.is_file() or not (model_dir / "config.json").is_file():
            raise FileNotFoundError("Grounding DINO or SAM 2 local model files are missing")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sam2.build_sam import build_sam2
        from sam2.modeling.sam import transformer as sam_attention
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        # SAM 2's optional CUDA extension is not needed. Windows installations
        # may lack Flash Attention, while PyTorch's math attention is supported.
        if self.device.type != "cuda" or not torch.backends.cuda.is_flash_attention_available():
            sam_attention.ALLOW_ALL_KERNELS = True
        try:
            self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
            self._make_prompt()
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                str(model_dir), local_files_only=True, disable_custom_kernels=True,
            ).to(self.device).eval()
            sam_model = build_sam2(
                config.get("sam2_config", "configs/sam2.1/sam2.1_hiera_l.yaml"),
                str(checkpoint), device=str(self.device), apply_postprocessing=False,
            )
            self.predictor = SAM2ImagePredictor(sam_model, max_hole_area=0, max_sprinkle_area=0)
        except BaseException:
            self.close()
            raise

    def _make_prompt(self):
        """Associate explicit tokenizer offsets with class aliases.

        This avoids discarding ambiguous decoded phrases such as 'car truck'.
        A class score is the maximum alias score; each alias score is the mean
        of its token probabilities, matching the prior annotation detector.
        """
        pieces, spans, offset = [], [], 0
        owners = {}
        for class_index, spec in enumerate(self.classes):
            aliases = spec.get("prompts") or [spec["name"]]
            if isinstance(aliases, str):
                aliases = [aliases]
            seen = set()
            for raw in aliases:
                alias = str(raw).strip().lower().strip(". ")
                if not alias or "." in alias:
                    raise ValueError(f"Prompt aliases must be nonempty phrases without periods: {raw!r}")
                if alias in seen:
                    continue
                seen.add(alias)
                if alias in owners and owners[alias] != class_index:
                    raise ValueError(f"Prompt {alias!r} belongs to more than one class")
                owners[alias] = class_index
                pieces.append(alias + ". ")
                spans.append((class_index, offset, offset + len(alias)))
                offset += len(alias) + 2
        self.prompt = "".join(pieces).strip()
        tokens = self.processor.tokenizer(self.prompt, return_offsets_mapping=True)
        # Grounding DINO's pretrained text limit is 256 tokens. Reject a long
        # custom class list instead of silently losing its final categories.
        if len(tokens["input_ids"]) > 256:
            raise ValueError("Class prompts exceed Grounding DINO's 256-token text limit")
        self.alias_tokens = []
        self.class_aliases = [[] for _ in self.classes]
        for class_index, start, end in spans:
            indexes = [i for i, (a, b) in enumerate(tokens["offset_mapping"]) if a < end and b > start]
            if not indexes:
                raise ValueError(f"No tokenizer tokens matched class {self.classes[class_index]['name']}")
            self.class_aliases[class_index].append(len(self.alias_tokens))
            self.alias_tokens.append(indexes)
        self.valid_tokens = sorted({i for indexes in self.alias_tokens for i in indexes})

    def _detect_boxes(self, rgb):
        torch = self.torch
        height, width = rgb.shape[:2]
        inputs = self.processor(images=self.Image.fromarray(rgb), text=self.prompt, return_tensors="pt").to(self.device)
        output = self.model(**inputs)
        # Text padding intentionally contains -inf. Only real prompt tokens
        # must be finite; checking all 256 positions would falsely fail.
        if not torch.isfinite(output.logits[:, :, self.valid_tokens]).all() or not torch.isfinite(output.pred_boxes).all():
            raise RuntimeError("Grounding DINO returned non-finite boxes or prompt scores")
        probabilities = output.logits[0].sigmoid()
        alias_scores = torch.stack([probabilities[:, idx].mean(-1) for idx in self.alias_tokens], dim=-1)
        alias_support = torch.stack([probabilities[:, idx].max(-1).values for idx in self.alias_tokens], dim=-1)
        scores = torch.stack([alias_scores[:, aliases].max(-1).values for aliases in self.class_aliases], dim=-1)
        confidence, class_index = scores.max(-1)
        support = torch.stack([alias_support[:, aliases].max(-1).values for aliases in self.class_aliases], dim=-1)
        chosen_support = support.gather(1, class_index[:, None]).squeeze(1)
        eligible = (confidence >= self.threshold) & (chosen_support >= self.text_threshold)
        boxes = self.box_convert(output.pred_boxes[0][eligible], "cxcywh", "xyxy")
        boxes *= boxes.new_tensor([width, height, width, height])
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        confidence, class_index, scores = confidence[eligible], class_index[eligible], scores[eligible]
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, confidence, class_index, scores = boxes[valid], confidence[valid], class_index[valid], scores[valid]
        keep = self.batched_nms(boxes, confidence, class_index, self.nms_iou)
        if keep.numel():
            keep = keep[self.nms(boxes[keep], confidence[keep], self.duplicate_iou)][:self.max_objects]
        results = []
        for j in keep.cpu().tolist():
            idx = int(class_index[j])
            all_scores = scores[j].float().cpu().tolist()
            ranked = sorted(all_scores, reverse=True)
            flags = ["dino_class_ambiguous"] if len(ranked) > 1 and ranked[0] - ranked[1] < 0.05 else []
            results.append({
                "box_xyxy": boxes[j].float().cpu().tolist(),
                "dino_box_xyxy": boxes[j].float().cpu().tolist(),
                "class_id": int(self.classes[idx]["id"]),
                "class_name": self.classes[idx]["name"],
                "score": float(confidence[j]),
                "class_scores": {spec["name"]: float(value) for spec, value in zip(self.classes, all_scores)},
                "sam_score": None, "mask_rle": None, "mask_area": 0, "flags": flags,
            })
        return results

    def _sam_context(self):
        if self.device.type == "cuda" and self.torch.cuda.is_bf16_supported():
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return contextlib.nullcontext()

    def _refine_mask(self, detection, mask, quality):
        """Validate geometry before replacing the proposal's bounding box."""
        np = self.np
        mask = np.asarray(mask, dtype=bool)
        area = int(mask.sum())
        detection["sam_score"] = float(quality) if math.isfinite(float(quality)) else None
        detection["mask_area"] = area
        if not math.isfinite(float(quality)):
            detection["flags"].append("sam_nonfinite_score_keep_dino")
            return
        if area < self.min_mask_pixels:
            detection["flags"].append("sam_empty_keep_dino" if not area else "sam_tiny_keep_dino")
            return
        ys, xs = np.where(mask)
        sam_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        x1, y1, x2, y2 = detection["dino_box_xyxy"]
        left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
        right, bottom = min(mask.shape[1], math.ceil(x2)), min(mask.shape[0], math.ceil(y2))
        seed_overlap = int(mask[top:bottom, left:right].sum())
        # A mask that lies mostly outside its seed or expands to unrelated
        # structures is kept only as a diagnostic flag. The seed is preserved.
        seed_area = max((x2 - x1) * (y2 - y1), 1.0)
        sam_box_area = (sam_box[2] - sam_box[0]) * (sam_box[3] - sam_box[1])
        if seed_overlap / area < 0.5 or sam_box_area / seed_area > 4.0:
            detection["flags"].append("sam_detached_keep_dino")
            return
        encoded = self.mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        counts = encoded["counts"]
        detection["mask_rle"] = {"size": [int(v) for v in encoded["size"]],
                                  "counts": counts.decode("ascii") if isinstance(counts, bytes) else counts}
        if self.box_source == "sam2":
            detection["box_xyxy"] = sam_box

    def detect(self, rgb) -> list[dict]:
        if self.closed:
            raise RuntimeError("Detector has already been closed")
        np, torch = self.np, self.torch
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("detect expects an H x W x 3 uint8 RGB array")
        if min(rgb.shape[:2]) < 1:
            raise ValueError("The image must not be empty")
        rgb = np.ascontiguousarray(rgb)
        with torch.inference_mode():
            detections = self._detect_boxes(rgb)
            if not detections:
                return []
            with self._sam_context():
                self.predictor.set_image(rgb)
                try:
                    for start in range(0, len(detections), self.sam_batch_size):
                        batch = detections[start:start + self.sam_batch_size]
                        boxes = np.asarray([item["dino_box_xyxy"] for item in batch], dtype=np.float32)
                        masks, quality, _ = self.predictor.predict(box=boxes, multimask_output=False)
                        masks = np.asarray(masks)
                        # SAM 2 squeezes only the first dimension: one box is
                        # [1,H,W], multiple boxes are [N,1,H,W].
                        if masks.ndim == 4 and masks.shape[1] == 1:
                            masks = masks[:, 0]
                        if masks.ndim == 2 and len(batch) == 1:
                            masks = masks[None]
                        if masks.shape != (len(batch), *rgb.shape[:2]):
                            raise RuntimeError(f"Unexpected SAM 2 mask shape: {masks.shape}")
                        quality = np.asarray(quality).reshape(-1)
                        if len(quality) != len(batch):
                            raise RuntimeError("SAM 2 score and prompt counts differ")
                        for item, mask, score in zip(batch, masks, quality):
                            self._refine_mask(item, mask, score)
                finally:
                    # Avoid retaining full image embeddings between samples.
                    self.predictor.reset_predictor()
        # Refinement can make two previously distinct seeds converge onto one
        # object. Remove only near-identical final boxes across all classes.
        if len(detections) > 1:
            boxes = torch.tensor([d["box_xyxy"] for d in detections], dtype=torch.float32)
            scores = torch.tensor([d["score"] for d in detections], dtype=torch.float32)
            keep = self.nms(boxes, scores, self.duplicate_iou).tolist()
            detections = [detections[i] for i in keep]
        return detections

    def close(self):
        """Release model references before the separate Qwen stage starts."""
        predictor = getattr(self, "predictor", None)
        if predictor is not None:
            predictor.reset_predictor()
        self.predictor = self.model = self.processor = None
        del predictor
        self.closed = True
        gc.collect()
        if hasattr(self, "torch") and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
