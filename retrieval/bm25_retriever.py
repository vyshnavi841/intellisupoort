import logging
import threading
from rank_bm25 import BM25Okapi
from retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

class BM25Retriever:
    _cached_chunks = []
    _cached_bm25 = None
    _lock = threading.RLock()

    def __init__(self, conn):
        self.chunks = []
        self.bm25 = None
        self.rebuild_index(conn)

    def rebuild_index(self, conn) -> None:
        with BM25Retriever._lock:
            # Check database chunk count
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM intellisupport.chunks;")
                    db_count = cur.fetchone()[0]
            except Exception as e:
                try:
                    conn.rollback()
                except Exception:
                    pass
                logger.warning(f"Failed to check chunk count (schema or table might not exist yet): {e}")
                self.chunks = []
                self.bm25 = None
                return

            # If cache is valid, use it
            if BM25Retriever._cached_bm25 is not None and len(BM25Retriever._cached_chunks) == db_count:
                self.chunks = BM25Retriever._cached_chunks
                self.bm25 = BM25Retriever._cached_bm25
                return

            # Rebuild cache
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
                        tokenized_corpus.append(row[2].lower().split())
            except Exception as e:
                try:
                    conn.rollback()
                except Exception:
                    pass
                logger.warning(f"BM25 index built empty - database schema or tables may not be initialized yet: {e}")
                self.bm25 = None
                return

            if tokenized_corpus:
                self.bm25 = BM25Okapi(tokenized_corpus)
                BM25Retriever._cached_chunks = self.chunks
                BM25Retriever._cached_bm25 = self.bm25
                logger.info(f"Rebuilt and cached BM25 index with {len(tokenized_corpus)} chunks.")
            else:
                self.bm25 = None
                BM25Retriever._cached_chunks = []
                BM25Retriever._cached_bm25 = None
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
