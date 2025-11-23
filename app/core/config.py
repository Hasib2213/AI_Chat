from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # API Settings
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "AI Chat Response Generator"
    VERSION: str = "1.0.0"
    
    # AI Provider Selection
    AI_PROVIDER: str = "gemini"  # "claude" or "gemini"
    
    # Anthropic API (if using Claude)
    ANTHROPIC_API_KEY: Optional[str] = None
    CLAUDE_MODEL: str = "claude-sonnet-4-20250514"
    
    # Google Gemini API (if using Gemini)
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-1.5-pro"  # or gemini-1.5-flash
    
    MAX_TOKENS: int = 2000
    
    # CORS Settings
    BACKEND_CORS_ORIGINS: list = ["*"]
    
    # Application Settings
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()