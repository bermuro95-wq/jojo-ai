
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app.core.auth import AuthenticatedUser, get_current_user
from app.services.supabase import supabase


router = APIRouter()


class ConversationCreate(BaseModel):
    title: Optional[str] = Field(default="New conversation", max_length=200)


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: str


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
    current: AuthenticatedUser = Depends(get_current_user),
):
    result = await supabase.request(
        method="GET",
        table="conversations",
        access_token=current.access_token,
        params={
            "select": "id,title,created_at,updated_at",
            "user_id": f"eq.{current.user['id']}",
            "order": "updated_at.desc",
        },
    )

    return result or []


@router.post("/conversations", response_model=ConversationOut, status_code=201)
async def create_conversation(
    body: ConversationCreate,
    current: AuthenticatedUser = Depends(get_current_user),
):
    now = datetime.now(timezone.utc).isoformat()

    payload = {
        "user_id": current.user["id"],
        "title": (body.title or "New conversation").strip() or "New conversation",
        "created_at": now,
        "updated_at": now,
    }

    result = await supabase.request(
        method="POST",
        table="conversations",
        access_token=current.access_token,
        params={"select": "id,title,created_at,updated_at"},
        json_body=payload,
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=502,
            detail="Conversation could not be created.",
        )

    return result[0]


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageOut],
)
async def list_conversation_messages(
    conversation_id: str,
    current: AuthenticatedUser = Depends(get_current_user),
):
    try:
        UUID(conversation_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )

    conversation = await supabase.request(
        method="GET",
        table="conversations",
        access_token=current.access_token,
        params={
            "select": "id",
            "id": f"eq.{conversation_id}",
            "user_id": f"eq.{current.user['id']}",
            "limit": "1",
        },
    )

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    result = await supabase.request(
        method="GET",
        table="messages",
        access_token=current.access_token,
        params={
            "select": "id,role,content,created_at",
            "conversation_id": f"eq.{conversation_id}",
            "user_id": f"eq.{current.user['id']}",
            "order": "created_at.asc",
        },
    )

    return result or []


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def get_conversation(
    conversation_id: str,
    current: AuthenticatedUser = Depends(get_current_user),
):
    try:
        UUID(conversation_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )

    result = await supabase.request(
        method="GET",
        table="conversations",
        access_token=current.access_token,
        params={
            "select": "id,title,created_at,updated_at",
            "id": f"eq.{conversation_id}",
            "user_id": f"eq.{current.user['id']}",
            "limit": "1",
        },
    )

    if not result:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return result[0]


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str,
    current: AuthenticatedUser = Depends(get_current_user),
):
    try:
        UUID(conversation_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        )

    result = await supabase.request(
        method="DELETE",
        table="conversations",
        access_token=current.access_token,
        params={
            "id": f"eq.{conversation_id}",
            "user_id": f"eq.{current.user['id']}",
        },
        prefer="return=representation",
    )

    if not result:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    return Response(status_code=204)
