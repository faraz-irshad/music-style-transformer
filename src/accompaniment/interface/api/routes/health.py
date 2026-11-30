"""Health check route."""
from fastapi import APIRouter, Request

from accompaniment.interface.api.dependencies import get_api_services

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    """Return mode, demo availability, and a healthy status."""
    services = get_api_services(request)
    return {
        "status": "ok",
        "mode": services.mode,
        "demo_ready": services.demo_ready,
    }
