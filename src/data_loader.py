from pathlib import Path
from typing import Iterable
import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def discover_dataset(data_dir: str | Path, split: str = "train") -> tuple[list[Path], np.ndarray, list[str]]:
    root = Path(data_dir)
    split_root = root / split if (root / split).is_dir() else root
    if not split_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {split_root}")
    class_dirs = sorted(p for p in split_root.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"At least two class directories are required in {split_root}")
    paths, labels = [], []
    for idx, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    paths.append(path); labels.append(idx)
                except (UnidentifiedImageError, OSError):
                    continue
    if not paths:
        raise ValueError(f"No valid images found in {split_root}")
    return paths, np.asarray(labels, dtype=np.int64), [p.name for p in class_dirs]

def load_image(path: str | Path, image_size: tuple[int, int]) -> np.ndarray:
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail(image_size, Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", image_size, (0, 0, 0))
            offset = ((image_size[0] - image.width) // 2, (image_size[1] - image.height) // 2)
            canvas.paste(image, offset)
            return np.asarray(canvas, dtype=np.float32) / 255.0
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or unreadable image: {path}") from exc

def load_split(data_dir: str | Path, split: str, image_size: tuple[int, int]):
    paths, y, classes = discover_dataset(data_dir, split)
    images = np.stack([load_image(path, image_size) for path in paths])
    return images, y, classes, paths
