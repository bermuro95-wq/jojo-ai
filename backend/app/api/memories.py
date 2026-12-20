from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
import uuid

router = APIRouter()

_memories: dict = {}


class MemoryCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    memory_type: str = Field(default="note", pattern="^(note|preference|fact|summary)$")
    metadata: Optional[dict] = None


class MemoryOut(BaseModel):
    id: str
    content: str
    memory_type: str
    created_at: str
    metadata: Optional[dict] = None


@router.get("/memories", response_model=List[MemoryOut])
async def list_memories():
    return list(_memories.values())


@router.post("/memories", response_model=MemoryOut)
async def create_memory(body: MemoryCreate):
    mem = {
        "id": str(uuid.uuid4()),
        "content": body.content,
        "memory_type": body.memory_type,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "metadata": body.metadata,
    }
    _memories[mem["id"]] = mem
    return mem


@router.delete("/memories/{memory_id}")
async def delete_memory(memory_id: str):
    if memory_id not in _memories:
        raise HTTPException(status_code=404, detail="Memory not found")
    del _memories[memory_id]
    return {"status": "deleted", "id": memory_id}
