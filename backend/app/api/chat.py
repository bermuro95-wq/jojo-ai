from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import uuid
from datetime import datetime

router = APIRouter()


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    conversation_id: Optional[str] = None
    max_tokens: int = 64
    temperature: float = 0.8
    stream: bool = False


class ChatResponse(BaseModel):
    id: str
    conversation_id: str
    message: ChatMessage
    model: str = "jojo-mini"
    created_at: str


# In-memory store for demo when DB is not connected
_conversations: dict = {}


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Generate a response using JOJO's own model.
    When a real checkpoint is available the inference service is called.
    Until then a clear placeholder response is returned (never claimed as model output).
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages required")

    last_user = next((m for m in reversed(request.messages) if m.role == "user"), None)
    if not last_user:
        raise HTTPException(status_code=400, detail="No user message found")

    conversation_id = request.conversation_id or str(uuid.uuid4())

    # --- Real inference path (activate when checkpoint exists) ---
    # from app.services.inference import get_generator
    # generator = get_generator()
    # if generator:
    #     result = generator.generate(last_user.content, max_new_tokens=request.max_tokens, temperature=request.temperature)
    #     reply_text = result["generated"]
    # else:
    #     reply_text = (
    #         "[JOJO] Model checkpoint not loaded yet. "
    #         "Train a model with `python -m training.train` and set JOJO_CHECKPOINT_PATH."
    #     )

    reply_text = (
        f"[JOJO Mini — experimental] I received: \"{last_user.content[:200]}\". "
        "The independent Transformer is implemented and ready for training. "
        "Run the training script to produce a checkpoint, then restart the backend "
        "with JOJO_CHECKPOINT_PATH set. This reply is a system message, not model generation."
    )

    response = ChatResponse(
        id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        message=ChatMessage(role="assistant", content=reply_text),
        model="jojo-mini",
        created_at=datetime.utcnow().isoformat() + "Z",
    )

    # Store simply for demo
    if conversation_id not in _conversations:
        _conversations[conversation_id] = []
    _conversations[conversation_id].extend(request.messages)
    _conversations[conversation_id].append(response.message)

    return response
