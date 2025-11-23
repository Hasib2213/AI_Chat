# API routes for AI suggestions
# ============================================================================

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from datetime import datetime
from typing import Optional
from app.services.ai_suggestions.ai_suggestions_schema import (
    GenerateRequest, GenerateResponse, RatingRequest, RatingResponse,
    ResponseOption, Category, Mood
)
from app.services.ai_suggestions.ai_suggestions import AISuggestionsService

router = APIRouter(prefix="/ai-suggestions", tags=["AI Suggestions"])
ai_service = AISuggestionsService()

@router.post("/generate", response_model=GenerateResponse)
async def generate_responses(request: GenerateRequest):
    """
    Generate AI-powered chat responses from text input
    
    - **category**: Type of response (reply, icebreaker, curveball)
    - **mood**: Tone/mood for the response
    - **input_text**: Message to respond to
    - **user_style**: Custom style for personalized mood
    - **num_responses**: Number of options (1-5)
    - **conversation_context**: Previous messages for context
    """
    
    start_time = datetime.now()
    
    # Validate personalize mood requires user_style
    if request.mood == Mood.PERSONALIZE and not request.user_style:
        raise HTTPException(
            status_code=400,
            detail="user_style is required when mood is 'personalize'"
        )
    
    try:
        # Build prompt
        prompt = ai_service.build_prompt(
            category=request.category,
            mood=request.mood,
            input_text=request.input_text,
            user_style=request.user_style,
            num_responses=request.num_responses,
            conversation_context=[msg.dict() for msg in request.conversation_context] if request.conversation_context else None
        )
        
        # Generate responses
        result = await ai_service.generate_responses(prompt)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return GenerateResponse(
            responses=[ResponseOption(**r) for r in result["responses"]],
            category=request.category,
            mood=request.mood,
            timestamp=datetime.now().isoformat(),
            processing_time_ms=round(processing_time, 2)
        )
    
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/generate-with-image", response_model=GenerateResponse)
async def generate_with_image(
    category: Category = Form(...),
    mood: Mood = Form(...),
    image: UploadFile = File(...),
    user_style: Optional[str] = Form(None),
    num_responses: int = Form(3)
):
    """
    Generate responses from a screenshot/image using OCR
    
    Upload an image containing text messages and get AI-generated responses
    """
    
    start_time = datetime.now()
    
    # Validate image
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await image.read()
        
        # Build prompt
        prompt = ai_service.build_prompt(
            category=category,
            mood=mood,
            input_text="Analyze the text in the uploaded image and generate appropriate responses based on the conversation shown",
            user_style=user_style,
            num_responses=num_responses
        )
        
        # Generate with image
        result = await ai_service.generate_responses(prompt, image_data)
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return GenerateResponse(
            responses=[ResponseOption(**r) for r in result["responses"]],
            category=category,
            mood=mood,
            timestamp=datetime.now().isoformat(),
            processing_time_ms=round(processing_time, 2)
        )
    
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/rate-response", response_model=RatingResponse)
async def rate_response(rating: RatingRequest):
    """
    Submit rating and feedback for a generated response
    
    Helps improve the AI by providing feedback on response quality
    """
    
    # In production, store this in a database
    # For now, just acknowledge the rating
    
    return RatingResponse(
        message="Rating submitted successfully",
        response_text=rating.response_text,
        rating=rating.rating,
        feedback=rating.feedback,
        timestamp=datetime.now().isoformat()
    )

@router.get("/categories")
async def get_categories():
    """Get all available response categories"""
    return {"categories": ai_service.get_all_categories()}

@router.get("/moods")
async def get_moods():
    """Get all available moods/tones"""
    return {"moods": ai_service.get_all_moods()}
