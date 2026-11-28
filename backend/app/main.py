import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.api.endpoints.analysis import router as analysis_router
from backend.app.core.dependencies import predictor

logging.basicConfig(level=logging.INFO,format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("phishing_platform")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s", settings.PROJECT_NAME)
    yield
    logger.info("Stopping %s", settings.PROJECT_NAME)


app = FastAPI(title=settings.PROJECT_NAME,description="PhishLens phishing screening API",version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(analysis_router, prefix=f"{settings.API_V1_STR}/analyze", tags=["analysis"])


@app.get("/", tags=["health"])
def root_route():
    return {"message": f"Welcome to {settings.PROJECT_NAME}", "docs_url": "/docs", "status": "active"}


@app.get(f"{settings.API_V1_STR}/health", tags=["health"])
def health_check():
    return {"status": "healthy"}


@app.get(f"{settings.API_V1_STR}/ready", tags=["health"])
def readiness_check():
    from backend.app.core.dependencies import predictor
    return {"status": "ready" if predictor is not None else "not_initialized"}
