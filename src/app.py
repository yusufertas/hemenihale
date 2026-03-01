from fastapi import FastAPI
from contextlib import asynccontextmanager

from src.auth.routes import auth_router
from src.db.main import initdb


@asynccontextmanager
async def lifespan(app: FastAPI):
    await initdb()
    yield


app = FastAPI(
    title="Otobid API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(auth_router, prefix="/api/v1/auth", tags=["auth"])
