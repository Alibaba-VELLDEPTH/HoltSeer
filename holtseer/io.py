"""Prompt parsing and portable experiment metadata."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def load_prompts(prompt=None, prompt_file=None):
    if (prompt is None) == (prompt_file is None):
        raise ValueError("Supply exactly one of --prompt and --prompt-file")
    if prompt is not None:
        values = [prompt]
    else:
        path = Path(prompt_file)
        if path.suffix.lower() == ".json":
            values = json.loads(path.read_text(encoding="utf-8-sig"))
            values = list(values.values()) if isinstance(values, dict) else values
        else:
            values = [
                line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
            ]
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(v, str) or not v.strip() for v in values)
    ):
        raise ValueError("Prompts must be a nonempty list or JSON mapping of nonempty strings")
    return [(f"{i:03d}", v) for i, v in enumerate(values)]


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def versions():
    result = {"python": platform.python_version()}
    for name in (
        "torch",
        "torchvision",
        "diffusers",
        "transformers",
        "accelerate",
        "lpips",
        "scikit-image",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def prepare_output(output_dir):
    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}. Use a new directory.")
    (path / "images").mkdir(parents=True, exist_ok=True)
    return path


def prompt_digest(prompts):
    return hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()
