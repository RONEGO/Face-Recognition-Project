import base64
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import cv2
import joblib
import numpy as np
from fastapi import HTTPException
from numpy.typing import NDArray
from PIL import Image
from skimage.feature import hog

from face_service.models import MAX_IMAGE_BYTES

IMAGE_SIZE = 128
MAX_IMAGE_PIXELS = 16_000_000


def decode_image_bgr(encoded: str) -> NDArray[np.uint8]:
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("image is too large")
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("too many pixels")
        buffer = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("failed to decode image")
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Ожидается JPEG или PNG в Base64, до 5 МиБ и 16 Мп.",
        ) from exc
    return np.asarray(decoded, dtype=np.uint8)


def extract_hog_features(
    aligned_face_bgr: NDArray[np.uint8], output_size: int = IMAGE_SIZE
) -> NDArray[np.float32]:
    resized = cv2.resize(
        aligned_face_bgr, (output_size, output_size), interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )
    return np.asarray(features, dtype=np.float32)


class HogLogRegPredictor:
    id = "hog-logreg"
    feature_names: list[str] = []
    input_type: Literal["image_base64"] = "image_base64"

    def __init__(self, path: Path, image_size: int = IMAGE_SIZE) -> None:
        self.image_size = image_size
        self.pipeline: Any = joblib.load(path)

    def predict(self, image_base64: str) -> int:
        image_bgr = decode_image_bgr(image_base64)
        features = extract_hog_features(image_bgr, self.image_size)
        prediction = self.pipeline.predict(features.reshape(1, -1))
        return int(prediction[0])
