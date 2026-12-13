from fastapi import FastAPI

from face_service.router import router

app = FastAPI(title="Face Recognition", version="0.0.1")
app.include_router(router)
