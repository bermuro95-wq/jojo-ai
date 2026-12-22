from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app.core.auth import AuthenticatedUser, get_current_user
from app.services.supabase import supabase


router = APIRouter()


class MemoryCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    memory_type: str = Field(
        default="note",
        pattern="^(note|preference|fact|summary)$",
    )
    metadata: Optional[dict] = None


class MemoryOut(BaseModel):
    id: str
    content: str
    memory_type: str
    created_at: str
    metadata: Optional[dict] = None


@router.get("/memories", response_model=list[MemoryOut])
async def list_memories(
    current: AuthenticatedUser = Depends(get_current_user),
):
    result = await supabase.request(
        method="GET",
        table="user_memories",
        access_token=current.access_token,
        params={
            "select": "id,content,memory_type,created_at,metadata",
            "user_id": f"eq.{current.user['id']}",
            "order": "created_at.desc",
        },
    )

    return result or []


@router.post("/memories", response_model=MemoryOut, status_code=201)
async def create_memory(
    body: MemoryCreate,
    current: AuthenticatedUser = Depends(get_current_user),
):
    content = body.content.strip()

    if not content:
        raise HTTPException(
            status_code=422,
            detail="Memory content cannot be empty.",
        )

    payload = {
        "user_id": current.user["id"],
        "content": content,
        "memory_type": body.memory_type,
        "metadata": body.metadata or {},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    result = await supabase.request(
        method="POST",
        table="user_memories",
        access_token=current.access_token,
        params={
            "select": "id,content,memory_type,created_at,metadata",
        },
        json_body=payload,
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=502,
            detail="Memory could not be created.",
        )

    return result[0]


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(
    memory_id: str,
    current: AuthenticatedUser = Depends(get_current_user),
):
    try:
        UUID(memory_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid memory ID.",
        )

    result = await supabase.request(
        method="DELETE",
        table="user_memories",
        access_token=current.access_token,
        params={
            "id": f"eq.{memory_id}",
            "user_id": f"eq.{current.user['id']}",
        },
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=404,
            detail="Memory not found.",
        )

    return Response(status_code=204)