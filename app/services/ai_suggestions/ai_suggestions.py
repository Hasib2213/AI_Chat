import anthropic
import google.generativeai as genai
import json
import base64
from typing import Optional, List, Dict
from app.core.config import settings

class AISuggestionsService:
    """Service for generating AI-powered chat responses"""
    
    def __init__(self):
        self.provider = settings.AI_PROVIDER.lower()
        
        if self.provider == "claude":
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY is required for Claude")
            self.client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        
        elif self.provider == "gemini":
            if not settings.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY is required for Gemini")
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.model = genai.GenerativeModel(settings.GEMINI_MODEL)
        
        else:
            raise ValueError(f"Unknown AI provider: {self.provider}")
    
    def get_category_context(self, category) -> str:
        """Get context description for each category"""
        contexts = {
            "reply": "Generate a response to continue an ongoing conversation naturally and engagingly",
            "icebreaker": "Generate an engaging conversation starter or opening line that captures attention and sparks interest",
            "curveball": "Generate a response to recover from an awkward or difficult situation with grace and charm"
        }
        return contexts.get(category if isinstance(category, str) else category.value)
    
    def get_mood_instructions(self, mood, user_style: Optional[str] = None) -> str:
        """Get tone instructions for each mood"""
        mood_str = mood if isinstance(mood, str) else mood.value
        
        instructions = {
            "casual": "relaxed, friendly, and approachable tone - like talking to a friend",
            "flirty": "playfully romantic, charming, and subtly suggestive tone with a spark",
            "nonchalant": "cool, unbothered, and effortlessly confident tone - keeping it chill",
            "playful": "fun, teasing, and lighthearted tone with humor and energy",
            "apologetic": "sincere, regretful, and genuinely sorry tone showing accountability",
            "encouraging": "supportive, motivating, and uplifting tone that inspires confidence",
            "sarcastic": "witty, slightly ironic, and clever tone with sophisticated humor",
            "curious": "inquisitive, interested, and genuinely engaged tone showing enthusiasm",
            "empathetic": "understanding, compassionate, and emotionally aware tone",
            "clapback": "clever, confident comeback with wit and attitude - standing your ground",
            "assertive": "direct, confident, and self-assured tone without being aggressive",
            "serious": "mature, thoughtful, and sincere tone for important conversations",
            "personalize": f"personalized tone matching this style: {user_style or 'natural and authentic'}"
        }
        return instructions.get(mood_str, instructions["casual"])
    
    def build_prompt(
        self,
        category,
        mood,
        input_text: Optional[str],
        user_style: Optional[str],
        num_responses: int,
        conversation_context: Optional[List[Dict]] = None
    ) -> str:
        """Build the prompt for AI"""
        
        context_text = ""
        if conversation_context:
            context_text = "\n\nConversation History:\n"
            for msg in conversation_context:
                sender = msg.get('sender', 'User')
                text = msg.get('text', '')
                context_text += f"{sender}: {text}\n"
        
        prompt = f"""{self.get_category_context(category)} with a {self.get_mood_instructions(mood, user_style)}.

Context: {input_text or 'No specific message provided - generate creative opening'}
{context_text}

Generate {num_responses} different response options. For each response:
1. Keep it natural and conversational (1-3 sentences max, unless context requires more depth)
2. Match the requested mood/tone perfectly and authentically
3. Be engaging, contextually appropriate, and show genuine personality
4. Avoid generic, cliché, or overused phrases
5. Consider conversation flow, timing, and the relationship dynamic
6. Make it sound like something a real person would actually say

Important: Responses should feel human, not robotic or overly polished.

Return ONLY valid JSON in this exact format with no preamble, markdown, or additional text:
{{
  "responses": [
    {{
      "text": "response text here",
      "confidence": 85,
      "explanation": "brief explanation of why this response works well in this context"
    }}
  ]
}}"""
        
        return prompt
    
    async def generate_responses(
        self,
        prompt: str,
        image_data: Optional[bytes] = None
    ) -> Dict:
        """Generate responses using selected AI provider"""
        
        if self.provider == "claude":
            return await self._generate_with_claude(prompt, image_data)
        elif self.provider == "gemini":
            return await self._generate_with_gemini(prompt, image_data)
    
    async def _generate_with_claude(self, prompt: str, image_data: Optional[bytes] = None) -> Dict:
        """Generate responses using Claude AI"""
        try:
            if image_data:
                message_content = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(image_data).decode('utf-8')
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            else:
                message_content = prompt
            
            message = self.client.messages.create(
                model=settings.CLAUDE_MODEL,
                max_tokens=settings.MAX_TOKENS,
                messages=[{
                    "role": "user",
                    "content": message_content
                }]
            )
            
            response_text = ""
            for block in message.content:
                if block.type == "text":
                    response_text += block.text
            
            cleaned = response_text.replace("```json", "").replace("```", "").strip()
            result = json.loads(cleaned)
            
            return result
        
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse Claude response: {str(e)}")
        except anthropic.APIError as e:
            raise Exception(f"Claude API error: {str(e)}")
        except Exception as e:
            raise Exception(f"Error with Claude: {str(e)}")
    
    async def _generate_with_gemini(self, prompt: str, image_data: Optional[bytes] = None) -> Dict:
        """Generate responses using Gemini AI"""
        try:
            # Safety settings - adjust as needed
            safety_settings = [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_NONE"
                }
            ]
            
            if image_data:
                import PIL.Image
                import io
                image = PIL.Image.open(io.BytesIO(image_data))
                response = self.model.generate_content(
                    [prompt, image],
                    safety_settings=safety_settings
                )
            else:
                response = self.model.generate_content(
                    prompt,
                    safety_settings=safety_settings
                )
            
            # Check if response was blocked
            if not response.text:
                raise ValueError("Response was blocked by Gemini safety filters")
            
            response_text = response.text
            
            # Clean and parse JSON
            cleaned = response_text.replace("```json", "").replace("```", "").strip()
            result = json.loads(cleaned)
            
            return result
        
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse Gemini response: {str(e)}\nRaw: {response_text[:200] if 'response_text' in locals() else 'N/A'}")
        except Exception as e:
            raise Exception(f"Gemini API error: {str(e)}")
    
    def get_all_categories(self) -> List[Dict]:
        """Get all available categories"""
        return [
            {
                "id": "reply",
                "name": "Reply with Confidence",
                "description": "Craft perfect responses to continue conversations",
                "icon": "💬"
            },
            {
                "id": "icebreaker",
                "name": "Break the Ice",
                "description": "Generate engaging conversation starters",
                "icon": "🔥"
            },
            {
                "id": "curveball",
                "name": "Handle Curveballs",
                "description": "Recover from awkward or difficult moments",
                "icon": "⚾"
            }
        ]
    
    def get_all_moods(self) -> List[Dict]:
        """Get all available moods"""
        return [
            {"id": "casual", "name": "Casual", "emoji": "😊", "description": "Relaxed and friendly"},
            {"id": "flirty", "name": "Flirty", "emoji": "😘", "description": "Playfully romantic"},
            {"id": "nonchalant", "name": "Nonchalant", "emoji": "😎", "description": "Cool and unbothered"},
            {"id": "playful", "name": "Playful", "emoji": "😜", "description": "Fun and teasing"},
            {"id": "apologetic", "name": "Apologetic", "emoji": "🙏", "description": "Sincere and regretful"},
            {"id": "encouraging", "name": "Encouraging", "emoji": "💪", "description": "Supportive and uplifting"},
            {"id": "sarcastic", "name": "Sarcastic", "emoji": "🙄", "description": "Witty and ironic"},
            {"id": "curious", "name": "Curious", "emoji": "🤔", "description": "Inquisitive and engaged"},
            {"id": "empathetic", "name": "Empathetic", "emoji": "❤️", "description": "Understanding and caring"},
            {"id": "clapback", "name": "Clap Back", "emoji": "👏", "description": "Clever comeback"},
            {"id": "assertive", "name": "Assertive", "emoji": "💼", "description": "Direct and confident"},
            {"id": "serious", "name": "Serious", "emoji": "🎯", "description": "Mature and thoughtful"},
            {"id": "personalize", "name": "Personalize", "emoji": "✨", "description": "Custom style"}
        ]