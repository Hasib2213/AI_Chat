from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from enum import Enum
from datetime import datetime

class Category(str, Enum):
    """Response categories"""
    REPLY = "reply"
    ICEBREAKER = "icebreaker"
    CURVEBALL = "curveball"

class Mood(str, Enum):
    """Response moods/tones"""
    CASUAL = "casual"
    FLIRTY = "flirty"
    NONCHALANT = "nonchalant"
    PLAYFUL = "playful"
    APOLOGETIC = "apologetic"
    ENCOURAGING = "encouraging"
    SARCASTIC = "sarcastic"
    CURIOUS = "curious"
    EMPATHETIC = "empathetic"
    CLAPBACK = "clapback"
    ASSERTIVE = "assertive"
    SERIOUS = "serious"
    PERSONALIZE = "personalize"

class ConversationMessage(BaseModel):
    """Individual message in conversation history"""
    sender: str
    text: str
    timestamp: Optional[str] = None

class ResponseOption(BaseModel):
    """Single response option"""
    text: str
    confidence: int = Field(ge=0, le=100)
    explanation: str
    rating: Optional[int] = Field(default=0, ge=0, le=5)

class GenerateRequest(BaseModel):
    """Request model for generating responses"""
    category: Category
    mood: Mood
    input_text: Optional[str] = None
    user_style: Optional[str] = None
    num_responses: int = Field(default=3, ge=1, le=5)
    conversation_context: Optional[List[ConversationMessage]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "category": "reply",
                "mood": "casual",
                "input_text": "Hey, what are you up to this weekend?",
                "num_responses": 3
            }
        }

class GenerateResponse(BaseModel):
    """Response model for generated suggestions"""
    responses: List[ResponseOption]
    category: Category
    mood: Mood
    timestamp: str
    processing_time_ms: float

class RatingRequest(BaseModel):
    """Request model for rating responses"""
    response_text: str
    rating: int = Field(ge=1, le=5)
    feedback: Optional[str] = None
    category: Optional[Category] = None
    mood: Optional[Mood] = None

class RatingResponse(BaseModel):
    """Response model for rating submission"""
    message: str
    response_text: str
    rating: int
    feedback: Optional[str]
    timestamp: str

class CategoryInfo(BaseModel):
    """Category information"""
    id: str
    name: str
    description: str
    icon: str

class MoodInfo(BaseModel):
    """Mood information"""
    id: str
    name: str
    emoji: str
    description: Optional[str] = None
