import base64
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from torch import Tensor, nn

from face_service.models import MAX_IMAGE_BYTES


def conv_bn_relu(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            conv_bn_relu(in_channels, out_channels, stride),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.activation = nn.ReLU()

    def forward(self, images: Tensor) -> Tensor:
        output: Tensor = self.activation(self.convs(images) + self.skip(images))
        return output


class SmallResNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 24, stride=2),
            nn.MaxPool2d(2),
            ResidualBlock(24, 24),
            ResidualBlock(24, 48, stride=2),
            ResidualBlock(48, 96, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96 * 4, num_classes)
        )

    def forward(self, images: Tensor) -> Tensor:
        logits: Tensor = self.classifier(self.features(images))
        return logits


def prepare_image(encoded: str, size: int) -> Tensor:
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("image is too large")
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("too many pixels")
            rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422, detail="Ожидается JPEG или PNG в Base64, до 5 МиБ и 16 Мп."
        ) from exc

    pixels = np.array(rgb, dtype=np.uint8).transpose(2, 0, 1)
    batch = torch.from_numpy(pixels).unsqueeze(0)
    return batch.to(torch.float32).div_(127.5).sub_(1.0)


class SmallResNetPredictor:
    id = "smallresnet"
    feature_names: list[str] = []
    input_type: Literal["image_base64"] = "image_base64"

    def __init__(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.identities: list[int] = checkpoint["identities"]
        self.image_size: int = checkpoint["image_size"]
        self.model = SmallResNet(len(self.identities)).eval()
        self.model.load_state_dict(checkpoint["weights"])

    @torch.inference_mode()
    def predict(self, image_base64: str) -> int:
        logits = self.model(prepare_image(image_base64, self.image_size))
        label = int(logits.argmax(dim=1).item())
        return self.identities[label]
