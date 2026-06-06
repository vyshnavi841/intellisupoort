import logging
from retrieval.vector_store import RetrievedChunk, VectorStore
from retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)

class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_retriever: BM25Retriever, alpha: float = 0.7):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.alpha = alpha

    def retrieve(self, query: str, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        candidate_k = top_k * 2
        
        # Perform dense and sparse retrieval
        vector_results = self.vector_store.similarity_search(query_embedding, top_k=candidate_k)
        bm25_results = self.bm25_retriever.search(query, top_k=candidate_k)
        
        # Maps for quick lookup by chunk_id
        vector_map = {chunk.chunk_id: chunk for chunk in vector_results}
        bm25_map = {chunk.chunk_id: chunk for chunk in bm25_results}
        
        all_chunk_ids = set(vector_map.keys()) | set(bm25_map.keys())
        merged = []
        
        for cid in all_chunk_ids:
            in_vector = cid in vector_map
            in_bm25 = cid in bm25_map
            
            if in_vector and in_bm25:
                v_chunk = vector_map[cid]
                b_chunk = bm25_map[cid]
                score = (self.alpha * v_chunk.score) + ((1.0 - self.alpha) * b_chunk.score)
                merged.append(RetrievedChunk(
                    chunk_id=cid,
                    doc_id=v_chunk.doc_id,
                    content=v_chunk.content,
                    score=score,
                    retrieval_method="hybrid"
                ))
            elif in_vector:
                v_chunk = vector_map[cid]
                score = self.alpha * v_chunk.score
                merged.append(RetrievedChunk(
                    chunk_id=cid,
                    doc_id=v_chunk.doc_id,
                    content=v_chunk.content,
                    score=score,
                    retrieval_method="vector"
                ))
            else:
                b_chunk = bm25_map[cid]
                score = (1.0 - self.alpha) * b_chunk.score
                merged.append(RetrievedChunk(
                    chunk_id=cid,
                    doc_id=b_chunk.doc_id,
                    content=b_chunk.content,
                    score=score,
                    retrieval_method="bm25"
                ))
                
        # Sort descending by combined score
        merged.sort(key=lambda x: x.score, reverse=True)
        return merged[:top_k]

    def retrieve_with_reranking(self, query: str, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        # Retrieve candidate pool of top_k * 3 chunks
        candidates = self.retrieve(query, query_embedding, top_k=top_k * 3)
        
        # Tokenize query for Jaccard similarity (lowercase and whitespace split)
        query_tokens = set(query.lower().split())
        
        reranked = []
        for chunk in candidates:
            chunk_tokens = set(chunk.content.lower().split())
            
            # Compute Jaccard Similarity: |A ∩ B| / |A ∪ B|
            if not query_tokens or not chunk_tokens:
                jaccard = 0.0
            else:
                intersection = len(query_tokens.intersection(chunk_tokens))
                union = len(query_tokens.union(chunk_tokens))
                jaccard = float(intersection) / union if union > 0 else 0.0
                
            # Apply reranking score boost: 0.8 * hybrid_score + 0.2 * jaccard_score
            rerank_score = (0.8 * chunk.score) + (0.2 * jaccard)
            
            reranked.append(RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                content=chunk.content,
                score=rerank_score,
                retrieval_method=chunk.retrieval_method
            ))
            
        # Re-sort after reranking
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_k]
