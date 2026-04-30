from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import settings
from app.database import Base, engine
from app.db_migrations import ensure_sqlite_schema_compatibility
from app.logging_utils import configure_logging, get_logger, structured_log
from app.services.storage_service import ensure_storage_dirs


def create_app() -> FastAPI:
    configure_logging()
    ensure_storage_dirs()
    Base.metadata.create_all(bind=engine)
    ensure_sqlite_schema_compatibility()

    app = FastAPI(title=settings.app_name)
    logger = get_logger(__name__)

    @app.exception_handler(RuntimeError)
    async def runtime_error_handler(request: Request, exc: RuntimeError):
        if "out of memory" in str(exc).lower():
            return JSONResponse(
                status_code=503,
                content={"error": "cuda_oom", "message": "GPU out of memory. Please retry with fewer images."},
            )
        return JSONResponse(status_code=500, content={"error": "runtime_error", "message": str(exc)})

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception):
        structured_log(
            logger,
            "api.unhandled_exception",
            method=request.method,
            path=str(request.url.path),
            error=str(exc),
        )
        return JSONResponse(status_code=500, content={"error": "internal_error", "message": str(exc)})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin, "http://127.0.0.1:3000", "http://localhost:3000"],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.mount("/storage", StaticFiles(directory="storage"), name="storage")
    return app


app = create_app()
