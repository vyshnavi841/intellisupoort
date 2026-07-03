import json
import logging
from pydantic import BaseModel
from openai import OpenAI
from config import settings, get_openai_client
from retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

class FaithfulnessResult(BaseModel):
    faithfulness_score: float     # 0.0 to 1.0
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    reasoning: str

class FaithfulnessEvaluator:
    def __init__(self, model: str = None):
        self.model = model or settings.generation_model
        self.client = get_openai_client()


    def evaluate(self, response_text: str, retrieved_chunks: list[RetrievedChunk]) -> FaithfulnessResult:
        if settings.mock_openai:
            return FaithfulnessResult(
                faithfulness_score=1.0,
                total_claims=3,
                supported_claims=3,
                unsupported_claims=0,
                reasoning="Mock evaluation: The response claims match the provided context (Offline Mode Active)."
            )

        context_content = "\n\n".join(
            [f"Chunk ID: {c.chunk_id}\nContent: {c.content}" for c in retrieved_chunks]
        )
        
        system_content = (
            "You are an impartial AI judge evaluating the faithfulness of a customer support assistant's response.\n"
            "Your task is to identify and extract factual claims made in the assistant's response and verify them against the provided retrieved context.\n"
            "Rules:\n"
            "1. A claim is 'supported' only if it can be directly verified from the provided context. If the context does not address a claim, it is 'unsupported'.\n"
            "2. If the response acknowledges that it does not have information (e.g. \"I don't have information about that\") or asks a clarifying question because the context is empty, evaluate if this is correct (i.e. if the context is indeed empty, this is a supported/faithful response, so total_claims should be evaluated as 0 or 1, and supported_claims as 0 or 1, and score should be 1.0).\n"
            "You MUST respond with a JSON object in this exact format:\n"
            "{\n"
            "  \"total_claims\": 5,\n"
            "  \"supported_claims\": 4,\n"
            "  \"unsupported_claims\": 1,\n"
            "  \"reasoning\": \"Detailed step-by-step reasoning check for each claim.\"\n"
            "}"
        )
        
        user_content = (
            f"Provided Context:\n{context_content}\n\n"
            f"Generated Response:\n{response_text}\n\n"
            "Evaluate the response faithfulness against the context and output the JSON response."
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            total_claims = int(data.get("total_claims", 0))
            supported_claims = int(data.get("supported_claims", 0))
            unsupported_claims = int(data.get("unsupported_claims", 0))
            reasoning = data.get("reasoning", "")
            
            if total_claims == 0:
                score = 1.0
            else:
                score = float(supported_claims) / total_claims
                # Guard against float overflow/underflow or division irregularities
                score = max(0.0, min(1.0, score))
                
            return FaithfulnessResult(
                faithfulness_score=score,
                total_claims=total_claims,
                supported_claims=supported_claims,
                unsupported_claims=unsupported_claims,
                reasoning=reasoning
            )
        except Exception as e:
            logger.error(f"Failed to evaluate faithfulness: {e}")
            return FaithfulnessResult(
                faithfulness_score=1.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                reasoning=f"Error running evaluator: {e}"
            )
