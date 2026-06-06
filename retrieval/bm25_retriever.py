import logging
from rank_bm25 import BM25Okapi
from retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self, conn):
        self.chunks = []
        self.bm25 = None
        self.rebuild_index(conn)

    def rebuild_index(self, conn) -> None:
        self.chunks = []
        tokenized_corpus = []
        
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, doc_id, content
                    FROM intellisupport.chunks;
                    """
                )
                rows = cur.fetchall()
                for row in rows:
                    chunk_data = {
                        "chunk_id": row[0],
                        "doc_id": row[1],
                        "content": row[2]
                    }
                    self.chunks.append(chunk_data)
                    # Tokenize chunk content by splitting on whitespace and lowercasing
                    tokenized_corpus.append(row[2].lower().split())
        except Exception as e:
            conn.rollback()
            logger.warning(f"BM25 index built empty - database schema or tables may not be initialized yet: {e}")
            self.bm25 = None
            return
            
        if tokenized_corpus:
            self.bm25 = BM25Okapi(tokenized_corpus)
            logger.info(f"Built BM25 index with {len(tokenized_corpus)} chunks.")
        else:
            self.bm25 = None
            logger.warning("BM25 index built empty - no chunks found in DB.")

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.bm25 or not self.chunks:
            return []
            
        # Tokenize the query the same way as during index building
        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)
        
        max_score = float(max(scores)) if len(scores) > 0 else 0.0
        if max_score <= 0.0:
            return []
            
        chunk_scores = []
        for chunk, score in zip(self.chunks, scores):
            normalized_score = float(score) / max_score
            chunk_scores.append((chunk, normalized_score))
            
        # Sort by normalized score descending
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Take top_k
        top_results = chunk_scores[:top_k]
        
        retrieved_chunks = []
        for chunk, score in top_results:
            retrieved_chunks.append(RetrievedChunk(
                chunk_id=chunk["chunk_id"],
                doc_id=chunk["doc_id"],
                content=chunk["content"],
                score=score,
                retrieval_method="bm25"
            ))
            
        return retrieved_chunks
