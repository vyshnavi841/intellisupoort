import json
import logging
from typing import List, Tuple
from pydantic import BaseModel
from openai import OpenAI
from config import settings, get_openai_client
from retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

class ChunkRelevanceScore(BaseModel):
    chunk_id: str
    score: int     # 0, 1, or 2
    reason: str

class RelevanceResult(BaseModel):
    relevance_score: float
    chunk_scores: list[ChunkRelevanceScore]
    query: str

class RelevanceEvaluator:
    def __init__(self, model: str = None):
        self.model = model or settings.generation_model
        self.client = get_openai_client()


    def evaluate(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> RelevanceResult:
        if settings.mock_openai:
            chunk_scores = [
                ChunkRelevanceScore(
                    chunk_id=c.chunk_id,
                    score=2,
                    reason="Mock evaluation: This chunk matches the query keywords (Offline Mode Active)."
                )
                for c in retrieved_chunks
            ]
            return RelevanceResult(
                relevance_score=1.0,
                chunk_scores=chunk_scores,
                query=query
            )

        if not retrieved_chunks:
            return RelevanceResult(relevance_score=0.0, chunk_scores=[], query=query)
            
        chunks_text = ""
        for c in retrieved_chunks:
            chunks_text += f"Chunk ID: {c.chunk_id}\nContent: {c.content}\n\n"
            
        system_content = (
            "You are an impartial AI judge evaluating the relevance of retrieved context chunks to a customer support query.\n"
            "For each retrieved chunk, rate its relevance to the customer's query on a scale of 0 to 2:\n"
            "- 0 = Not relevant: The chunk does not contain any information helping to answer the query.\n"
            "- 1 = Partially relevant: The chunk contains some context or related terms but does not directly answer the query.\n"
            "- 2 = Highly relevant: The chunk contains information that directly answers the query or is vital to forming the answer.\n\n"
            "You MUST respond with a JSON object in this exact format:\n"
            "{\n"
            "  \"chunk_scores\": [\n"
            "    {\"chunk_id\": \"chunk_doc_001_0\", \"score\": 2, \"reason\": \"Detailed explanation of why this score was given.\"}\n"
            "  ]\n"
            "}"
        )
        
        user_content = (
            f"Customer Query: {query}\n\n"
            f"Retrieved Chunks:\n{chunks_text}\n"
            "Rate each chunk and output the JSON response."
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
            
            raw_scores = data.get("chunk_scores", [])
            scores_map = {item.get("chunk_id"): item for item in raw_scores}
            
            chunk_scores = []
            total_possible_score = 2 * len(retrieved_chunks)
            total_actual_score = 0
            
            for chunk in retrieved_chunks:
                matched = scores_map.get(chunk.chunk_id)
                if matched:
                    score = int(matched.get("score", 0))
                    # Bound between 0 and 2
                    score = max(0, min(2, score))
                    reason = matched.get("reason", "Evaluated by judge.")
                else:
                    score = 0
                    reason = "Not evaluated or missing from LLM response."
                    
                chunk_scores.append(ChunkRelevanceScore(
                    chunk_id=chunk.chunk_id,
                    score=score,
                    reason=reason
                ))
                total_actual_score += score
                
            relevance_score = float(total_actual_score) / total_possible_score if total_possible_score > 0 else 0.0
            relevance_score = max(0.0, min(1.0, relevance_score))
            
            return RelevanceResult(
                relevance_score=relevance_score,
                chunk_scores=chunk_scores,
                query=query
            )
        except Exception as e:
            logger.error(f"Failed to evaluate relevance: {e}")
            # Fallback
            fallback_scores = [
                ChunkRelevanceScore(chunk_id=c.chunk_id, score=0, reason=f"Error during evaluation: {e}")
                for c in retrieved_chunks
            ]
            return RelevanceResult(
                relevance_score=0.0,
                chunk_scores=fallback_scores,
                query=query
            )

    def evaluate_batch(self, queries_and_chunks: list[tuple[str, list[RetrievedChunk]]]) -> list[RelevanceResult]:
        return [self.evaluate(q, chunks) for q, chunks in queries_and_chunks]
