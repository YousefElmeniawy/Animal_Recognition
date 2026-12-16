from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

@dataclass
class Config:
    image_size: tuple[int, int] = (128, 128)
    color_bins: int = 16
    confidence_threshold: float = 0.60
    top_k: int = 3
    random_state: int = 42
    feature_mode: str = "combined"
    model_name: str = "linear_svm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Config":
        values = dict(values)
        if "image_size" in values:
            values["image_size"] = tuple(values["image_size"])
        return cls(**values)
