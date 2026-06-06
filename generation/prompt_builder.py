from typing import List, Dict
from retrieval.vector_store import RetrievedChunk
from classification.intent_classifier import IntentResult

class PromptBuilder:
    def build_rag_prompt(self, query: str, retrieved_chunks: list[RetrievedChunk], intent: IntentResult) -> list[dict]:
        system_content = (
            "You are Nexora's AI Support Assistant. Nexora is a B2B project management tool.\n"
            "You must answer the user's questions based ONLY on the provided context chunks.\n"
            "If the provided context is insufficient to answer the query, you must say exactly: "
            "\"I don't have information about that\". Do NOT make up answers, assume, or extrapolate beyond the provided text.\n"
            f"The detected query intent is '{intent.intent}' (confidence: {intent.confidence:.2f}). "
            "Adopt an appropriate customer support tone based on this intent."
        )
        
        chunks_formatted = []
        for idx, chunk in enumerate(retrieved_chunks):
            chunks_formatted.append(
                f"[{idx + 1}] Doc ID: {chunk.doc_id}, Chunk ID: {chunk.chunk_id}\n"
                f"Content: {chunk.content}"
            )
        context_text = "\n\n".join(chunks_formatted)
        
        user_content = (
            f"Here is the retrieved context:\n\n{context_text}\n\n"
            f"Customer's Query: {query}\n\n"
            "Answer the query using only the provided context. Cite the chunk_id(s) that were used in your response."
        )
        
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

    def build_clarification_prompt(self, query: str, intent: IntentResult) -> list[dict]:
        system_content = (
            "You are Nexora's AI Support Assistant. Nexora is a B2B project management tool.\n"
            "We could not find any relevant documentation in our knowledge base matching the user's query.\n"
            f"The detected query intent is '{intent.intent}'.\n"
            "Politely acknowledge the lack of information in our current database, and ask a helpful, "
            "specific clarifying question to assist the user in refining their query so we can retrieve the correct support documents."
        )
        
        user_content = f"Customer's Query: {query}"
        
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

    def estimate_prompt_tokens(self, messages: list[dict]) -> int:
        return int(sum(len(m.get("content", "").split()) * 1.3 for m in messages))
