"""Offline, batched Qwen3-VL semantic review of existing detector boxes.

Only Qwen assigns semantics. Same-image context and deterministic brightening
are evidence views of one model, not independent model votes. This module does
not alter geometry, add detections or replace labels; the pipeline owns export.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

from .taxonomy import (VERSION, build_prompt, build_temporal_prompt, decide, decide_verified, decide_temporal, needs_recheck,
                       normalized_result, uses_broad_van_semantics, validate_classes)


class SemanticReviewer:
    """Review items with id/image_path/box_xyxy/class_id/class_name, in order.

    Heavy libraries and GPU weights are loaded lazily. Call close() before
    loading another GPU model. Input identity and configuration hashes are
    returned for the orchestration layer's durable cache.
    """

    def __init__(self, config: dict[str, Any], class_specs: list[dict[str, Any]]):
        self.config = {
            "min_pixels": 65536, "max_pixels": 393216, "max_new_tokens": 192,
            "batch_size": 4, "recheck_batch_size": 2, "load_in_4bit": True,
            "device": "cuda", "mode": "class_review", **config,
        }
        self.mode = self.config["mode"]
        if self.mode not in ("class_review", "verify_classify"):
            raise ValueError("semantic.mode must be class_review or verify_classify")
        self.classes = validate_classes(class_specs)
        self.names = [s["name"] for s in self.classes]
        self.name_to_id = {s["name"]: s["id"] for s in self.classes}
        self.id_to_name = {s["id"]: s["name"] for s in self.classes}
        self.prompt = build_prompt(self.classes, self.mode)
        self.temporal_config = {"enabled": False, "min_crop_side": 224,
                                "batch_size": 2, "max_neighbor_views": 3,
                                **self.config.get("temporal", {})}
        self.temporal_enabled = self.mode == "verify_classify" and self.temporal_config["enabled"]
        self.temporal_prompt = build_temporal_prompt(self.classes)
        self.broad_van = uses_broad_van_semantics(self.classes)
        for name in ("min_pixels", "max_pixels", "max_new_tokens", "batch_size", "recheck_batch_size"):
            if not isinstance(self.config[name], int) or self.config[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.config["min_pixels"] > self.config["max_pixels"]:
            raise ValueError("min_pixels must not exceed max_pixels")
        if not self.config.get("model_path"):
            raise ValueError("semantic.model_path must point to local Qwen3-VL weights")
        self.model_path = Path(self.config["model_path"]).expanduser().resolve()
        self.device = str(self.config["device"])
        if self.config["load_in_4bit"] and not self.device.startswith("cuda"):
            raise ValueError("The configured NF4 runtime requires a CUDA device")
        self.model = self.processor = self.torch = None
        self.runtime_versions: dict[str, Any] = {}
        # Content signatures of the small model/processor manifests distinguish
        # local model configuration changes without rehashing 16 GB of weights.
        self.model_manifest_hashes = {}
        for name in ("config.json", "model.safetensors.index.json", "preprocessor_config.json",
                     "tokenizer_config.json", "chat_template.json"):
            path = self.model_path / name
            if path.is_file():
                self.model_manifest_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        signature_data = {"version": VERSION, "config": self.config,
                          "class_specs": self.classes, "prompt": self.prompt,
                          "model_manifests": self.model_manifest_hashes,
                          "policy": ("two_pass_presence_and_class" if self.mode == "verify_classify"
                                     else "clear_consistent_two_pass_changes"),
                          "original_class_supplied": False, "do_sample": False,
                          "temporal_views": self.temporal_enabled,
                          "temporal_prompt": self.temporal_prompt if self.temporal_enabled else None}
        self.signature = hashlib.sha256(json.dumps(signature_data, ensure_ascii=False,
                                                   sort_keys=True).encode("utf-8")).hexdigest()

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"Qwen local model is missing: {self.model_path}")
        import torch
        import transformers
        try:
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("Qwen3-VL requires the supplied semantic environment (transformers 4.57.6)") from exc
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Qwen semantic review needs CUDA; no CUDA device is available")
        self.torch = torch
        torch.set_num_threads(4)
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                 ) if self.device.startswith("cuda") else torch.float32
        kwargs = {"local_files_only": True, "torch_dtype": dtype,
                  "device_map": {"": self.device}, "attn_implementation": "sdpa"}
        self.runtime_versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                                 "dtype": str(dtype), "device": self.device}
        if self.config["load_in_4bit"]:
            import bitsandbytes
            self.runtime_versions["bitsandbytes"] = bitsandbytes.__version__
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"],
            )
        # No automatic download, trust_remote_code or external API is involved.
        processor = AutoProcessor.from_pretrained(
            self.model_path, local_files_only=True, min_pixels=self.config["min_pixels"],
            max_pixels=self.config["max_pixels"], padding_side="left",
        )
        processor.tokenizer.padding_side = "left"
        # The fast processor keeps the local manifest's size dictionary even
        # when min/max_pixels attributes are overridden. Make both explicit.
        processor.image_processor.size = {"shortest_edge": self.config["min_pixels"],
                                          "longest_edge": self.config["max_pixels"]}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(self.model_path, **kwargs).eval()
        self.processor = processor

    @staticmethod
    def _bounds(box: list[float], width: int, height: int, pad: float) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = map(float, box)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            raise ValueError("Review target has an invalid box")
        dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
        bounds = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
                  min(width, math.ceil(x2 + dx)), min(height, math.ceil(y2 + dy)))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise ValueError("Review target is outside the source image")
        return bounds

    @classmethod
    def _enlarge(cls, image: Any, minimum_side: int = 224) -> Any:
        from PIL import Image
        scale = max(1.0, minimum_side / min(image.size))
        if scale == 1:
            return image
        resized = image.resize(tuple(max(1, round(v * scale)) for v in image.size), Image.Resampling.LANCZOS)
        image.close()
        return resized

    @classmethod
    def _views(cls, item: dict[str, Any], verification: bool = False,
               minimum_side: int = 0, contextual_primary: bool = False) -> dict[str, Any]:
        from PIL import Image, ImageDraw
        import numpy as np
        path = Path(item["image_path"])
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        crop_bounds = cls._bounds(item["box_xyxy"], *image.size, pad=0 if verification else .15)
        context_bounds = cls._bounds(item["box_xyxy"], *image.size, pad=1.1)
        crop = image.crop(crop_bounds)
        context = image.crop(context_bounds)
        a, b, _, _ = context_bounds
        x1, y1, x2, y2 = item["box_xyxy"]
        image.close()
        pixels = np.asarray(crop)
        risk = {"small": min(crop.size) < 48 or crop.width * crop.height < 48 * 48,
                "dark": float(pixels.mean()) < 80,
                "truncated": x1 <= 2 or y1 <= 2 or x2 >= image.width - 2 or y2 >= image.height - 2}
        native_size = crop.size
        refined = [crop, context]
        if float(pixels.mean()) < 80:
            shadow = np.round(255 * (pixels.astype(np.float32) / 255) ** .6).astype("uint8")
            refined.append(Image.fromarray(shadow))
        if minimum_side:
            refined = [cls._enlarge(view, minimum_side) for view in refined]
        # Draw after resizing: two native pixels can obscure almost half of a
        # 9-pixel-wide target when the whole crop is subsequently enlarged.
        context = refined[1]
        sx, sy = context.width / (context_bounds[2]-a), context.height / (context_bounds[3]-b)
        ImageDraw.Draw(context).rectangle(((x1-a)*sx, (y1-b)*sy, (x2-a)*sx, (y2-b)*sy),
                                          outline=(0, 255, 80), width=2)
        hashes = [hashlib.sha256(json.dumps(view.size).encode() + view.tobytes()).hexdigest()
                  for view in refined]
        return {"primary": refined[:2] if contextual_primary else refined[:1], "refined": refined, "view_hashes": hashes,
                "crop_xyxy": crop_bounds, "context_xyxy": context_bounds,
                "brightened": len(refined) == 3, "risk": risk, "native_crop_size": native_size,
                "contextual_primary": contextual_primary}

    def _temporal_views(self, metadata: dict[str, Any], views: dict[str, Any]) -> dict[str, Any] | None:
        from PIL import Image, ImageDraw
        import numpy as np
        reliable = metadata.get("reliable", metadata.get("status") == "available")
        if not reliable:
            return None
        neighbors = metadata.get("views", [])
        neighbors = sorted(neighbors, key=lambda n: n.get("quality_score", 0), reverse=True)
        neighbors = neighbors[:min(3, max(1, int(self.temporal_config["max_neighbor_views"])))]
        neighbors = sorted(neighbors, key=lambda n: n.get("frame_index", 0))
        if not neighbors:
            return None
        original, refined = [views["primary"][0].copy()], [views["refined"][1].copy()]
        ImageDraw.Draw(original[0]).rectangle((0, 0, original[0].width-1, original[0].height-1),
                                               outline=(0, 255, 80), width=2)
        try:
            for neighbor in neighbors:
                with Image.open(neighbor["image_path"]) as opened:
                    image = opened.convert("RGB")
                native_size = image.size
                image = self._enlarge(image, int(self.temporal_config["min_crop_side"]))
                pixels = np.asarray(image)
                if float(pixels.mean()) < 100:
                    enhanced = np.round(255 * (pixels.astype(np.float32) / 255) ** .6).astype("uint8")
                    second = Image.fromarray(enhanced)
                else:
                    second = image.copy()
                # Keep exact association bounds visible in both passes; the
                # padding around a crop is context, never part of the target.
                crop_box = neighbor.get("crop_box_xyxy")
                if crop_box is None and "box_xyxy" in neighbor and "crop_xyxy" in neighbor:
                    a, b = neighbor["crop_xyxy"][:2]
                    x1, y1, x2, y2 = neighbor["box_xyxy"]
                    crop_box = [x1-a, y1-b, x2-a, y2-b]
                if crop_box is None:
                    crop_box = [0, 0, native_size[0]-1, native_size[1]-1]
                sx, sy = image.width / native_size[0], image.height / native_size[1]
                marked_box = [crop_box[0]*sx, crop_box[1]*sy, crop_box[2]*sx, crop_box[3]*sy]
                for view in (image, second):
                    ImageDraw.Draw(view).rectangle(marked_box, outline=(0, 255, 80), width=2)
                original.append(image)
                refined.append(second)
            descriptions = ["第1幅为当前候选。"] + [
                f"第{i+2}幅为同一候选关联帧，距当前{n.get('offset_seconds', 0):+.2f}秒。"
                for i, n in enumerate(neighbors)]
            hashes = {name: [hashlib.sha256(json.dumps(v.size).encode() + v.tobytes()).hexdigest() for v in images]
                      for name, images in (("temporal_primary", original), ("temporal_refined", refined))}
            return {"temporal_primary": original, "temporal_refined": refined,
                    "description": "".join(descriptions), "selected_neighbors": neighbors,
                    "view_hashes": hashes, "reliable": bool(reliable), "exact_bounds_marked": True}
        except Exception:
            for image in original + refined:
                image.close()
            raise

    def _infer_batch(self, requests: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
        texts, images = [], []
        suffix = ("\n只判断图像中央的目标。" if variant == "primary" else
                  "\n第一幅为目标原色局部，后续为同一目标的上下文或提亮视图。绿色框只用于定位，"
                  "可能未覆盖完整车身，请观察与框内连续相连的整个车身。不要判断附近其他车辆。"
                  "提亮不新增细节，多图不是独立模型。")
        if self.mode == "verify_classify":
            suffix = (
                "\n第一幅为候选框紧裁剪。判断这整个框的主体是不是一个真实目标，而不是寻找任意小车。"
                "背景主体请明确no；实在看不清则uncertain。"
                if variant == "primary" else
                "\n第一幅是候选框紧裁剪，第二幅绿色框严格标记同一个待验证候选。若有第三幅，则只是第一幅的提亮版本。"
                "只核对绿色框所指的主体，框外车辆不属于该候选；大框内偶然出现很小车辆也不代表大框正确。"
                "绿色框可以帮助判断主体位置和结构，不可无视它转而选择附近清楚的目标。"
                "该候选若确为目标，再判断它的最终类别；若主体为背景则no；看不清或无法确定主体则uncertain。"
                "提亮不新增细节，多视图仍为同一个模型的证据。"
            )
        temporal = variant.startswith("temporal_")
        if temporal:
            suffix = ("\n本次为原色时序核验，优先使用较清楚的匹配邻帧判同一目标。"
                      if variant == "temporal_primary" else
                      "\n本次为定位和明暗对照复核。第一幅绿色框表示当前候选位置，后续为同一关联候选局部；"
                      "过暗邻帧适度提亮，仍看不清则uncertain，不能用绿色框外邻车判类。")
        inputs = generated = None
        try:
            for request in requests:
                views = request[variant]
                images.extend(views)
                prompt = self.temporal_prompt if temporal else self.prompt
                extra = request.get("description", "") if temporal else ""
                if variant == "primary" and request.get("contextual_primary"):
                    extra += "第一幅为放大的候选紧裁剪，第二幅绿色框在上下文中定位同一候选；只判断框主体。"
                content = [{"type": "image"} for _ in views] + [{"type": "text", "text": prompt + suffix + extra}]
                texts.append(self.processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
            inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
            started = time.perf_counter()
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=max(288, self.config["max_new_tokens"]) if temporal else self.config["max_new_tokens"],
                                                do_sample=False, use_cache=True)
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            seconds = (time.perf_counter() - started) / len(requests)
            raw_outputs = self.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if len(raw_outputs) != len(requests):
                raise RuntimeError("Qwen returned a different number of results than requested")
            results = []
            for raw in raw_outputs:
                try:
                    result = normalized_result(raw, self.names, self.broad_van, self.mode)
                    error = None
                except (TypeError, ValueError) as exc:
                    error = str(exc)
                    result = {"class_name": "unknown", "body_type": "unknown", "readability": "unreadable",
                              "alternative": "none", "evidence": "Invalid structured response", "format_warnings": []}
                    if self.mode == "verify_classify":
                        result["target_presence"] = "uncertain"
                results.append({**result, "raw_output": raw, "parse_error": error,
                                "seconds": seconds, "batch_size": len(requests), "variant": variant})
            return results
        finally:
            del inputs, generated

    def _predict(self, requests: list[dict[str, Any]], variant: str, size: int) -> list[dict[str, Any]]:
        results = []
        for offset in range(0, len(requests), size):
            batch = requests[offset:offset+size]
            retry = False
            try:
                batch_results = self._infer_batch(batch, variant)
            except self.torch.cuda.OutOfMemoryError:
                if len(batch) <= 1:
                    raise RuntimeError("Qwen ran out of GPU memory even at batch size 1; release other GPU jobs or lower max_pixels")
                retry = True
            if retry:
                # Leave the exception scope before retrying so traceback-held
                # input/output tensors do not occupy memory during the retry.
                gc.collect()
                self.torch.cuda.empty_cache()
                batch_results = self._predict(batch, variant, max(1, len(batch)//2))
            results.extend(batch_results)
        return results

    def review(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        for item in items:
            for key in ("id", "image_path", "box_xyxy", "class_id", "class_name"):
                if key not in item:
                    raise ValueError(f"Review item is missing {key}")
            if self.id_to_name.get(item["class_id"]) != item["class_name"]:
                raise ValueError("Review item class ID/name differs from configured taxonomy")
        if len({item["id"] for item in items}) != len(items):
            raise ValueError("Review item IDs must be unique within a batch")
        self._ensure_model()
        prepared = []
        temporal_prepared: dict[int, dict[str, Any]] = {}
        try:
            for item in items:
                prepared.append(self._views(item, verification=self.mode == "verify_classify",
                    minimum_side=int(self.temporal_config["min_crop_side"]) if self.temporal_enabled else 0,
                    contextual_primary=self.temporal_enabled))
            primary = self._predict(prepared, "primary", self.config["batch_size"])
            indices = [i for i, (item, result) in enumerate(zip(items, primary))
                       if self.mode == "verify_classify" or needs_recheck(item["class_name"], result)]
            repeated = self._predict([prepared[i] for i in indices], "refined", self.config["recheck_batch_size"])
            rechecks = dict(zip(indices, repeated))
            triggers = {}
            if self.temporal_enabled:
                for index, (item, first, views) in enumerate(zip(items, primary, prepared)):
                    metadata = item.get("temporal_evidence", {})
                    risks = {**views["risk"], **metadata.get("risk", {})}
                    trigger = [name for name in ("small", "dark", "truncated") if risks.get(name)]
                    base = decide_verified(item["class_name"], first, rechecks.get(index))
                    if base[0] in ("delete", "uncertain"):
                        trigger.append(base[0])
                    triggers[index] = trigger
                    if trigger:
                        temporal_views = self._temporal_views(metadata, views)
                        if temporal_views is not None:
                            temporal_prepared[index] = temporal_views
            temporal_indices = list(temporal_prepared)
            temporal_requests = list(temporal_prepared.values())
            temporal_first = dict(zip(temporal_indices, self._predict(temporal_requests,
                "temporal_primary", int(self.temporal_config["batch_size"])))) if temporal_requests else {}
            temporal_second = dict(zip(temporal_indices, self._predict(temporal_requests,
                "temporal_refined", int(self.temporal_config["batch_size"])))) if temporal_requests else {}
            result_rows = []
            for index, (item, first, views) in enumerate(zip(items, primary, prepared)):
                second = rechecks.get(index)
                decide_fn = decide_verified if self.mode == "verify_classify" else decide
                decision, proposed, reason = decide_fn(item["class_name"], first, second)
                temporal = temporal_prepared.get(index)
                metadata = item.get("temporal_evidence", {})
                if self.temporal_enabled:
                    risk = {**views["risk"], **metadata.get("risk", {})}
                    stationary = metadata.get("stationary_tracks", metadata.get("motion", {}).get("stationary_tracks"))
                    if stationary is None:
                        # Older evidence records already carry measured motion;
                        # use those values without treating missing data as zero.
                        neighbors = metadata.get("views", [])
                        stationary = bool(neighbors) and all(
                            n.get("displacement_from_original", float("inf")) <= max(1.0, .02*risk.get("short_side_pixels", 0))
                            and .96 <= n.get("total_scale", 0) <= 1.04 for n in neighbors)
                    wide_background = (not risk.get("small") and risk.get("area_fraction", 0) >= .20
                                       and risk.get("short_side_pixels", 0) >= 128)
                    decision, proposed, reason = decide_temporal(item["class_name"], first, second,
                        temporal_first.get(index), temporal_second.get(index),
                        reliable_association=bool(temporal and temporal["reliable"]),
                        risky=any(risk.get(name) for name in ("small", "dark", "truncated")),
                        stationary_association=bool(stationary), wide_background=wide_background)
                target_presence = ("no" if decision == "delete" else
                                   "yes" if decision in ("keep", "change") else "uncertain")
                result_rows.append({
                    "id": item["id"], "original_class_id": item["class_id"],
                    "proposed_class_id": self.name_to_id[proposed] if proposed is not None else None,
                    "original_class_name": item["class_name"], "proposed_class_name": proposed,
                    "decision": decision, "primary": first, "recheck": second, "reason": reason,
                    "mode": self.mode, "target_presence": target_presence,
                    "seconds": first["seconds"] + (second["seconds"] if second else 0)
                        + temporal_first.get(index, {}).get("seconds", 0) + temporal_second.get(index, {}).get("seconds", 0),
                    "signature": self.signature, "runtime_versions": self.runtime_versions,
                    "evidence": {key: views[key] for key in ("view_hashes", "crop_xyxy", "context_xyxy", "brightened", "risk", "native_crop_size")},
                    "original_class_supplied": False, "independent_semantic_models": 1,
                    "temporal_used": temporal is not None,
                    "temporal_evidence": metadata if self.temporal_enabled else None,
                    "temporal_inference": {"primary": temporal_first.get(index), "recheck": temporal_second.get(index),
                        "reliable": bool(temporal and temporal["reliable"]), "trigger": triggers.get(index, []),
                        "stationary_association": bool(stationary), "wide_background_geometry": bool(wide_background),
                        "exact_bounds_marked": bool(temporal and temporal["exact_bounds_marked"]),
                        "selected_neighbors": temporal["selected_neighbors"] if temporal else [],
                        "view_hashes": temporal["view_hashes"] if temporal else {}} if self.temporal_enabled else None,
                })
            return result_rows
        finally:
            for views in prepared:
                for image in views["refined"]:
                    image.close()
            for views in temporal_prepared.values():
                for name in ("temporal_primary", "temporal_refined"):
                    for image in views[name]:
                        image.close()

    def close(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self.torch is not None and self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def __enter__(self) -> "SemanticReviewer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
