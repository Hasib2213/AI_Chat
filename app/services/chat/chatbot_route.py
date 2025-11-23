from fastapi import APIRouter

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.get("/")
async def chat_info():
    """Chat endpoint placeholder"""
    return {"message": "Chat endpoints coming soon"}