
"""Authenticated document management using Supabase."""

from datetime import datetime, timezone
from pathlib import PurePosixPath
from uuid import UUID, uuid4
import re

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.auth import AuthenticatedUser, get_current_user
from app.services.supabase import supabase

router = APIRouter()

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_EXTRACTED_TEXT = 50_000
ALLOWED_CONTENT_TYPES = {
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
}


def _safe_filename(filename: str | None) -> str:
    """Remove directory components and unsafe filename characters."""

    name = PurePosixPath((filename or "document").replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name[:180] or "document"


def _extract_text(content: bytes, content_type: str) -> str | None:
    """Extract text only from explicitly supported text formats."""

    if content_type not in ALLOWED_CONTENT_TYPES:
        return None

    try:
        return content.decode("utf-8-sig")[:MAX_EXTRACTED_TEXT]
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded text file must use UTF-8 encoding.",
        )


@router.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    current: AuthenticatedUser = Depends(get_current_user),
):
    """Upload document metadata and extracted text to Supabase."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    filename = _safe_filename(file.filename)
    content_type = file.content_type or "application/octet-stream"

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum size is 10 MB.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty files cannot be uploaded.",
        )

    extracted_text = _extract_text(content, content_type)

    user_id = current.user["id"]
    document_id = str(uuid4())
    storage_path = f"{user_id}/{document_id}/{filename}"

    # Store metadata and extracted text in the user's Supabase account.
    # Binary file storage will be added after the Storage bucket is configured.
    result = await supabase.request(
        method="POST",
        table="uploaded_documents",
        access_token=current.access_token,
        params={"select": "id,filename,storage_path,content_type,size_bytes,created_at"},
        json_body={
            "id": document_id,
            "user_id": user_id,
            "filename": filename,
            "storage_path": storage_path,
            "content_type": content_type,
            "size_bytes": len(content),
            "extracted_text": extracted_text,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=502,
            detail="Document metadata could not be saved.",
        )

    return {
        **result[0],
        "text_extracted": extracted_text is not None,
        "storage_status": "metadata_only",
    }


@router.get("/documents")
async def list_documents(
    current: AuthenticatedUser = Depends(get_current_user),
):
    """List only the authenticated user's documents."""

    return await supabase.request(
        method="GET",
        table="uploaded_documents",
        access_token=current.access_token,
        params={
            "select": "id,filename,storage_path,content_type,size_bytes,created_at",
            "user_id": f"eq.{current.user['id']}",
            "order": "created_at.desc",
        },
    )


@router.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    current: AuthenticatedUser = Depends(get_current_user),
):
    """Delete a document record belonging to the authenticated user."""

    try:
        UUID(doc_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID.",
        )

    result = await supabase.request(
        method="DELETE",
        table="uploaded_documents",
        access_token=current.access_token,
        params={
            "id": f"eq.{doc_id}",
            "user_id": f"eq.{current.user['id']}",
            "select": "id",
        },
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {"status": "deleted", "id": doc_id}
