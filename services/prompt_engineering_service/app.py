"""Uvicorn entry point: python -m uvicorn app:app."""
from prompt_service.api.routes import create_app

app = create_app()
