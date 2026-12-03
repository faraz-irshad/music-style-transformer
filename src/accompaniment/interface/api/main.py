"""FastAPI application factory."""
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI

from accompaniment.interface.api.dependencies import ApiServices, build_api_services
from accompaniment.interface.api.routes.health import router as health_router
from accompaniment.interface.api.routes.jobs import router as jobs_router
from accompaniment.interface.api.routes.results import router as results_router

from pathlib import Path
from fastapi.staticfiles import StaticFiles

WEB_DIST = Path(__file__).resolve().parents[4] / "web" / "dist"

def create_app(services: ApiServices | None = None) -> FastAPI:
    """Create the local accompaniment API application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = services or build_api_services()
        yield
        app.state.services.close()

    app = FastAPI(
        title="Style-conditioned piano accompaniment",
        lifespan=lifespan,
    )
    app.include_router(health_router, prefix="/api")
    app.include_router(jobs_router, prefix="/api")
    app.include_router(results_router, prefix="/api")

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
    
app = create_app()
