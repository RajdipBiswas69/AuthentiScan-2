"""
schemas/requests.py
---------------------
Pydantic request bodies for the JSON (non-multipart) endpoints. File-upload
endpoints (image/video/audio) use FastAPI's `UploadFile`/`File(...)`
directly in the router signature and don't need a schema class here.
"""

from __future__ import annotations

from pydantic import BaseModel


class TextRequest(BaseModel):
    text: str
