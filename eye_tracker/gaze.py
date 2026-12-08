"""L2CS-Net gaze direction estimator (ResNet-50, Gaze360 weights), reimplemented on torchvision.

The network outputs two 90-bin classifications over [-180, 180) degrees. The expected value of
each softmax is the angle estimate. Angles are in the image frame:

    yaw   > 0  -> gaze points toward image-left   (dx = -sin(yaw) * cos(pitch))
    pitch > 0  -> gaze points toward image-top    (dy = -sin(pitch))

Reference: Abdelrahman et al., "L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained
Environments", 2022. The upstream demo pipeline labels these two outputs the other way round;
the names here follow the network heads (fc_yaw_gaze, fc_pitch_gaze) and the upstream drawing code.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_BINS = 90


def pick_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _build_network():
    import torch.nn as nn
    import torchvision

    class L2CSNet(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = torchvision.models.resnet50(weights=None)
            # Same attribute names as the checkpoint, so its keys load directly.
            self.conv1, self.bn1, self.relu, self.maxpool = backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
            self.layer1, self.layer2, self.layer3, self.layer4 = (
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            self.avgpool = backbone.avgpool
            self.fc_yaw_gaze = nn.Linear(2048, _BINS)
            self.fc_pitch_gaze = nn.Linear(2048, _BINS)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            x = self.avgpool(x).flatten(1)
            return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)

    return L2CSNet()


def preprocess(rgb_crop: np.ndarray) -> np.ndarray:
    """Face crop (RGB uint8, any size) -> normalised CHW float32 at 448x448, as in the reference."""
    img = cv2.resize(rgb_crop, (224, 224), interpolation=cv2.INTER_LINEAR)
    img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class L2CSGaze:
    def __init__(self, weights_file: Path, device: str = "auto"):
        import torch

        self._torch = torch
        self.device = pick_device(device)
        net = _build_network()
        state = torch.load(str(weights_file), map_location="cpu", weights_only=True)
        missing, unexpected = net.load_state_dict(state, strict=False)
        extra = [k for k in unexpected if not k.startswith("fc_finetune")]
        if missing or extra:
            raise RuntimeError(f"L2CS checkpoint does not match the network: missing={missing}, unexpected={extra}")
        self.net = net.to(self.device).eval()
        self._idx = torch.arange(_BINS, dtype=torch.float32, device=self.device)

    def predict(self, rgb_crops: list[np.ndarray]) -> np.ndarray:
        """Face crops (RGB) -> array (n, 2) of [yaw_deg, pitch_deg]."""
        if not rgb_crops:
            return np.zeros((0, 2), dtype=np.float32)
        torch = self._torch
        batch = torch.from_numpy(np.stack([preprocess(c) for c in rgb_crops])).to(self.device)
        with torch.inference_mode():
            yaw_logits, pitch_logits = self.net(batch)
            yaw = (torch.softmax(yaw_logits, dim=1) * self._idx).sum(dim=1) * 4.0 - 180.0
            pitch = (torch.softmax(pitch_logits, dim=1) * self._idx).sum(dim=1) * 4.0 - 180.0
        return torch.stack([yaw, pitch], dim=1).float().cpu().numpy()
