import logging
from pydantic import BaseModel
from openai import OpenAI
from config import settings, get_openai_client

logger = logging.getLogger(__name__)

class GeneratedResponse(BaseModel):
    response_text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ResponseGenerator:
    def __init__(self, model: str = None, max_tokens: int = 512, temperature: float = 0.2):
        self.model = model or settings.generation_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = get_openai_client()


    def generate(self, messages: list[dict]) -> GeneratedResponse:
        if settings.mock_openai:
            import re
            query = ""
            context_citations = []
            for msg in messages:
                content = msg.get("content", "")
                if msg.get("role") == "user" and "Query:" in content:
                    parts = content.split("Query:")
                    if len(parts) > 1:
                        query = parts[1].strip()
                chunks = re.findall(r"chunk_[a-zA-Z0-9_]+", content)
                for c in chunks:
                    if c != "chunk_id" and c not in context_citations:
                        context_citations.append(c)
            
            if not context_citations:
                text = "[MOCK Clarification] I don't have information about that in our documentation. Can you provide more details about your request?"
            else:
                citations_str = ", ".join(context_citations)
                text = f"[MOCK Grounded Response] Based on the documentation in {citations_str}, here is the information: To perform this action, navigate to your dashboard settings and follow the steps. (Offline Mode Active)"
            
            return GeneratedResponse(
                response_text=text,
                model="mock-gpt",
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            choice = response.choices[0]
            text = choice.message.content or ""
            usage = response.usage
            
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens = usage.total_tokens if usage else 0
            
            return GeneratedResponse(
                response_text=text,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens
            )
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            raise

    def generate_with_fallback(self, messages: list[dict], fallback_messages: list[dict]) -> GeneratedResponse:
        resp = self.generate(messages)
        
        # Check fallback condition: text too short (< 20 chars) or contains "i don't know"
        text_lower = resp.response_text.lower()
        if len(resp.response_text) < 20 or "i don't know" in text_lower:
            logger.info("First response triggered fallback logic.")
            try:
                fallback_resp = self.generate(fallback_messages)
                if len(fallback_resp.response_text) > len(resp.response_text):
                    return fallback_resp
            except Exception as e:
                logger.error(f"Fallback response generation failed: {e}. Returning original.")
                
        return resp
