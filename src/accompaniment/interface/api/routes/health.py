"""Health check route."""
from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    """Return an uncomplicated healthy response."""
    return {"status": "ok"}
