"""Inspect the unified local runtime and weights without loading model weights."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any


EXPECTED = {
    "torch": "2.7.1+cu128",
    "torchvision": "0.22.1+cu128",
    "numpy": "1.26.4",
    "transformers": "4.57.6",
    "tokenizers": "0.22.2",
    "huggingface-hub": "0.36.2",
    "safetensors": "0.8.0",
    "accelerate": "1.14.0",
    "bitsandbytes": "0.50.2",
    "hydra-core": "1.3.2",
    "iopath": "0.1.10",
    "Pillow": "12.3.0",
    "opencv-python": "4.11.0.86",
    "PyYAML": "6.0.2",
    "pycocotools": "2.0.10",
    "SAM-2": "1.0",
}


def probe(workspace: Path, *, require_cuda: bool = False, imports: bool = True) -> dict[str, Any]:
    workspace = workspace.resolve()
    sam_repo = workspace / "Grounded-SAM-2-main" / "Grounded-SAM-2-main"
    errors: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {
        "ok": False,
        "workspace": str(workspace),
        "python": {"executable": sys.executable, "version": platform.python_version(), "prefix": sys.prefix, "base_prefix": sys.base_prefix},
        "packages": {},
        "imports": {},
        "cuda": {},
        "models": {},
        "errors": errors,
        "warnings": warnings,
    }
    if sys.version_info[:2] != (3, 10):
        warnings.append("The validated Python version is 3.10; this interpreter uses a different version.")
    for name, expected in EXPECTED.items():
        item: dict[str, Any] = {"expected": expected}
        try:
            dist = importlib.metadata.distribution(name)
            item.update(version=dist.version, location=str(dist.locate_file("")), matches=dist.version == expected)
            if dist.version != expected:
                errors.append(f"{name}: expected {expected}, found {dist.version}")
        except importlib.metadata.PackageNotFoundError:
            item.update(version=None, matches=False)
            errors.append(f"Missing package: {name}")
        result["packages"][name] = item

    if imports:
        for module_name in ("torch", "torchvision", "transformers", "bitsandbytes", "accelerate", "numpy", "cv2", "PIL", "yaml", "pycocotools.mask", "sam2"):
            try:
                module = importlib.import_module(module_name)
                result["imports"][module_name] = {"ok": True, "file": str(getattr(module, "__file__", ""))}
                if module_name == "sam2":
                    module_file = Path(module.__file__).resolve()
                    if sam_repo.resolve() not in module_file.parents:
                        warnings.append(f"SAM 2 imports from {module_file}, outside the expected local repository. Run install.ps1 to bind the intended source.")
            except Exception as exc:
                result["imports"][module_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                errors.append(f"Cannot import {module_name}: {type(exc).__name__}: {exc}")
        try:
            import torch
            cuda: dict[str, Any] = {"available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda, "device_count": torch.cuda.device_count(), "devices": []}
            if cuda["available"]:
                for index in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(index)
                    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                    cuda["devices"].append({"index": index, "name": props.name, "compute_capability": list(torch.cuda.get_device_capability(index)), "total_memory_gib": round(total_bytes / 2**30, 2), "free_memory_gib": round(free_bytes / 2**30, 2), "bfloat16_supported": props.major >= 8})
            elif require_cuda:
                errors.append("CUDA is unavailable; the configured Qwen NF4 runtime requires a supported NVIDIA GPU.")
            else:
                warnings.append("CUDA is unavailable. Extraction can run on CPU; the default Qwen NF4 stage needs NVIDIA CUDA.")
            result["cuda"] = cuda
        except Exception as exc:
            errors.append(f"CUDA probe failed: {type(exc).__name__}: {exc}")
    elif require_cuda:
        errors.append("--require-cuda cannot be combined with --no-imports.")

    def check_model(name: str, directory: Path, required: list[str]) -> None:
        files = []
        for relative in required:
            path = directory / relative
            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            files.append({"file": relative, "exists": exists, "bytes": size})
            if not exists or not size:
                errors.append(f"Missing or empty {name} file: {path}")
        result["models"][name] = {"directory": str(directory), "files": files, "ok": all(row["exists"] and row["bytes"] > 0 for row in files)}

    check_model("grounding_dino", sam_repo / "models" / "grounding-dino-tiny", ["config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json"])
    check_model("sam2", sam_repo, ["sam2/build_sam.py", "sam2/configs/sam2.1/sam2.1_hiera_l.yaml", "checkpoints/sam2.1_hiera_large.pt"])
    qwen_dir = workspace / "qwen_van_review" / "models" / "Qwen3-VL-8B-Instruct"
    qwen_files = ["config.json", "preprocessor_config.json", "tokenizer.json", "chat_template.json", "model.safetensors.index.json"]
    index_path = qwen_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shards = sorted(set(index["weight_map"].values()))
            if not shards:
                errors.append("Qwen weight index contains no shards.")
            qwen_files.extend(shards)
        except Exception as exc:
            errors.append(f"Cannot read Qwen weight index: {type(exc).__name__}: {exc}")
    check_model("qwen3_vl", qwen_dir, qwen_files)
    warnings.append("SAM 2 CUDA extensions are disabled on this Windows setup; the core segmentation model runs with PyTorch CUDA. Optional connected-component postprocessing is unavailable.")
    result["ok"] = not errors
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--no-imports", action="store_true", help="Inspect package metadata and local weights only.")
    parser.add_argument("--output", type=Path, help="Optionally save the JSON report at this path.")
    args = parser.parse_args()
    report = probe(args.workspace, require_cuda=args.require_cuda, imports=not args.no_imports)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
