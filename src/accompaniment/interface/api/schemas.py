"""HTTP response schemas."""
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health endpoint response."""

    status: str


class ErrorResponse(BaseModel):
    """Error response shared by API routes."""

    error: str
