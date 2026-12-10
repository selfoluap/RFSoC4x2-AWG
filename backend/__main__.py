"""python -m backend: the web backend (FastAPI) that the desktop app talks to.

RFSOC_BACKEND_HOST (default 127.0.0.1) and RFSOC_BACKEND_PORT (default 8001) set where it
listens; RFSOC_BITFILE selects the bitstream. The backend has no login.
"""

import os

import uvicorn

uvicorn.run(
    "backend.backend:app",
    host=os.environ.get("RFSOC_BACKEND_HOST", "127.0.0.1"),
    port=int(os.environ.get("RFSOC_BACKEND_PORT", "8001")),
)
