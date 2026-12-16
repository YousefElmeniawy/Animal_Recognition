from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

class ResNet18Embedder:
    def __init__(self):
        self.weights = ResNet18_Weights.DEFAULT
        self.transform = self.weights.transforms()
        model = resnet18(weights=self.weights)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])
        self.model.eval()

    @torch.no_grad()
    def transform_paths(self, paths: list[Path]) -> np.ndarray:
        features = []
        for path in paths:
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB")).unsqueeze(0)
            vector = self.model(tensor).flatten(1).numpy()[0]
            features.append(vector)
        return np.asarray(features, dtype=np.float32)
