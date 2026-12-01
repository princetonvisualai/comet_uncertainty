"""Load benchmark images from image files or referenced parquet rows.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import math
import os
from typing import Dict, List, Optional

from PIL import Image


_PARQUET_DATASET_CACHE = {}


def load_benchmark_image(row: Dict, images_root: str = "", dataset_root: str = "") -> Optional[Image.Image]:
    """Load the row's parquet or file image, returning None for a row without an image reference."""
    parquet_ref = row.get("image_parquet")
    if parquet_ref:
        return _load_image_from_parquet_ref(parquet_ref, dataset_root)

    image_path = row.get("image") or row.get("image_path")
    if not image_path:
        return None
    return Image.open(_resolve_image_path(str(image_path), images_root)).convert("RGB")


def _resolve_image_path(path: str, images_root: str) -> str:
    """Resolve a relative image filename under the configured benchmark image root."""
    if os.path.isabs(path) or not images_root:
        return path
    return os.path.join(images_root, path)


def _load_image_from_parquet_ref(ref: Dict, dataset_root: str = "") -> Optional[Image.Image]:
    """Retrieve a referenced dataset row and decode its benchmark-specific image fields."""
    ds = _load_parquet_dataset(ref, dataset_root)
    row = ds[int(ref["row_idx"])]
    benchmark = str(ref.get("benchmark", "")).lower()

    if benchmark in {"mmmu", "mmmu_pro"}:
        images = []
        for key in list(ref.get("image_keys") or []):
            img = _as_pil_image(row.get(key))
            if img is not None:
                images.append(img)
        if not images:
            return None
        if len(images) == 1:
            return images[0]
        return _compose_numbered_grid(images)

    if benchmark == "mmstar":
        return _as_pil_image(row.get(str(ref.get("image_key", "image"))))

    raise ValueError(f"Unsupported parquet-backed benchmark image ref: {benchmark!r}")


def _load_parquet_dataset(ref: Dict, dataset_root: str = ""):
    """Open or reuse the parquet dataset for a benchmark root and split."""
    benchmark = str(ref.get("benchmark", "")).lower()
    dataset_root = str(dataset_root or "")
    if not dataset_root:
        raise ValueError("Set benchmark_cache.dataset_root for parquet-backed benchmark images.")
    split = str(ref.get("split", "validation"))
    key = (benchmark, dataset_root, split)
    if key in _PARQUET_DATASET_CACHE:
        return _PARQUET_DATASET_CACHE[key]

    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError(
            "Parquet-backed benchmark rows require the `datasets` package."
        ) from exc

    if benchmark in {"mmmu", "mmmu_pro"}:
        parquet_files = _find_mmmu_parquet_files(dataset_root, split)
        if not parquet_files:
            raise FileNotFoundError(f"No MMMU parquet files found under {dataset_root} for split={split}")
        ds = load_dataset("parquet", data_files=parquet_files, split="train")
    elif benchmark == "mmstar":
        parquet = _find_first_existing(dataset_root, ["mmstar.parquet", "MMStar/mmstar.parquet"])
        if parquet is None:
            raise FileNotFoundError(f"Could not find mmstar.parquet under {dataset_root}")
        ds = load_dataset("parquet", data_files=[parquet], split="train")
    else:
        raise ValueError(f"Unsupported parquet-backed benchmark image ref: {benchmark!r}")

    _PARQUET_DATASET_CACHE[key] = ds
    return ds


def _find_mmmu_parquet_files(base: str, split: str) -> List[str]:
    """Locate the split's parquet files at the dataset root or in subject subdirectories."""
    import glob

    direct = sorted(glob.glob(os.path.join(base, f"{split}-*.parquet")))
    if direct:
        return direct
    return sorted(glob.glob(os.path.join(base, "*", f"{split}-*.parquet")))


def _find_first_existing(base: str, candidates: List[str]) -> Optional[str]:
    """Return the first existing candidate path under the dataset root."""
    for candidate in candidates:
        path = os.path.join(base, candidate)
        if os.path.exists(path):
            return path
    return None


def _as_pil_image(obj) -> Optional[Image.Image]:
    """Convert a supported image object, byte payload, or file reference to RGB."""
    if obj is None:
        return None
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, dict):
        if obj.get("bytes") is not None:
            import io

            return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
        if obj.get("path"):
            return Image.open(obj["path"]).convert("RGB")
    if isinstance(obj, (bytes, bytearray)):
        import io

        return Image.open(io.BytesIO(obj)).convert("RGB")
    if isinstance(obj, str) and obj and os.path.exists(obj):
        return Image.open(obj).convert("RGB")
    return None


def _thumbnail_copy(image: Image.Image, max_side: int = 1024) -> Image.Image:
    """Create a resized copy of an image for use in a composite."""
    out = image.copy()
    out.thumbnail((max_side, max_side))
    return out


def _compose_numbered_grid(images: List[Image.Image], tile_max_side: int = 1024) -> Image.Image:
    """Arrange multiple question images in a numbered grid for a single model input."""
    if len(images) == 1:
        return _thumbnail_copy(images[0], max_side=tile_max_side)

    tiles = [_thumbnail_copy(img, max_side=tile_max_side) for img in images]
    cols = 2 if len(tiles) > 1 else 1
    rows = int(math.ceil(len(tiles) / cols))
    max_w = max(img.width for img in tiles)
    max_h = max(img.height for img in tiles)
    margin = 24
    label_pad = 40
    canvas = Image.new(
        "RGB",
        (cols * max_w + (cols + 1) * margin, rows * (max_h + label_pad) + (rows + 1) * margin),
        color=(255, 255, 255),
    )
    try:
        from PIL import ImageDraw

        draw = ImageDraw.Draw(canvas)
    except Exception:
        draw = None
    for idx, img in enumerate(tiles, start=1):
        r = (idx - 1) // cols
        c = (idx - 1) % cols
        x = margin + c * max_w + c * margin
        y = margin + r * (max_h + label_pad) + r * margin
        canvas.paste(img, (x, y + label_pad))
        if draw is not None:
            draw.rectangle([x, y + label_pad, x + img.width, y + label_pad + img.height], outline=(0, 0, 0), width=2)
            draw.text((x, y), f"Panel {idx}", fill=(0, 0, 0))
    return canvas
