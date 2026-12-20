from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
import uuid

router = APIRouter()

# Demo in-memory store
_store: dict = {}


class ConversationCreate(BaseModel):
    title: Optional[str] = "New conversation"


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


@router.get("/conversations", response_model=List[ConversationOut])
async def list_conversations():
    return list(_store.values())


@router.post("/conversations", response_model=ConversationOut)
async def create_conversation(body: ConversationCreate):
    now = datetime.utcnow().isoformat() + "Z"
    conv = {
        "id": str(uuid.uuid4()),
        "title": body.title or "New conversation",
        "created_at": now,
        "updated_at": now,
    }
    _store[conv["id"]] = conv
    return conv


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    if conversation_id not in _store:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return _store[conversation_id]


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if conversation_id not in _store:
        raise HTTPException(status_code=404, detail="Conversation not found")
    del _store[conversation_id]
    return {"status": "deleted", "id": conversation_id}
