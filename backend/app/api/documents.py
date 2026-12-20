from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import uuid
from datetime import datetime

router = APIRouter()

_docs: dict = {}


@router.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    content = await file.read()
    # Basic text extraction for plain text / markdown
    text = ""
    if file.content_type and "text" in file.content_type:
        try:
            text = content.decode("utf-8", errors="ignore")[:50000]
        except Exception:
            text = ""

    doc = {
        "id": str(uuid.uuid4()),
        "filename": file.filename,
        "content_type": file.content_type,
        "size": len(content),
        "text_preview": text[:500] if text else None,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    _docs[doc["id"]] = doc
    return doc


@router.get("/documents")
async def list_documents():
    return list(_docs.values())


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id not in _docs:
        raise HTTPException(status_code=404, detail="Document not found")
    del _docs[doc_id]
    return {"status": "deleted"}
