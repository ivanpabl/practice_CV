"""Подменяемый классификатор и необязательная модель MobileNetV3 на CPU."""

import os
from pathlib import Path

import numpy as np


class TestClassifier:
    labels = ("bus", "car", "truck")

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        """Детерминированные логиты от среднего каждого канала RGB."""
        return batch.mean(axis=(2, 3)).astype(np.float32)


class TorchClassifier:
    def __init__(self, weights_path: str) -> None:
        import torch  # ty: ignore[import-not-found] -- опциональная CPU-среда
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small  # ty: ignore[import-not-found]

        self.torch = torch
        self.labels = tuple(MobileNet_V3_Small_Weights.IMAGENET1K_V1.meta["categories"])
        self.network = mobilenet_v3_small(weights=None).cpu()
        # Файл должен содержать state_dict именно IMAGENET1K_V1, без pickle-классов.
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.network.load_state_dict(state)
        self.network.eval()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            output = self.network(self.torch.from_numpy(batch.copy()).cpu())
        return output.cpu().numpy()


def load() -> TestClassifier | TorchClassifier:
    """По умолчанию без сети/весов; CV_P4_WEIGHTS включает реальный CPU."""
    path = os.getenv("CV_P4_WEIGHTS")
    if path:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return TorchClassifier(path)
    return TestClassifier()