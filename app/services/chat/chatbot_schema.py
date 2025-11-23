from pydantic import BaseModel
from typing import Optional

class ChatMessage(BaseModel):
    """Chat message schema"""
    message: str
    sender: str
    timestamp: Optional[str] = None