from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from face_service.models import ServiceInfo

app = FastAPI(title="Face Recognition", version="0.1.0")


@app.get("/health", response_class=PlainTextResponse, summary="Проверка доступности сервиса")
def health() -> str:
    return "ok"


@app.get("/info", response_model=ServiceInfo, summary="Описание сервиса")
def info() -> ServiceInfo:
    return ServiceInfo(
        name="Face Recognition",
        purpose="Сравнение моделей на CelebA и предсказание identity по готовым признакам.",
        input_format="json",
        models=[],
    )
