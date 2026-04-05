"""
main.py

Entry point — run with:  python main.py
Or directly via uvicorn: uvicorn agentic_rag.api.app:app --reload
"""

import uvicorn
from agentic_rag.core.config import get_settings


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "agentic_rag.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level="info",
    )