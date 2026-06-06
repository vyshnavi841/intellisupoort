from typing import List
from pydantic import BaseModel

class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    content: str
    score: float           # similarity score (0.0 to 1.0)
    retrieval_method: str  # "vector", "bm25", or "hybrid"

class VectorStore:
    def __init__(self, conn):
        self.conn = conn

    def similarity_search(self, query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
        emb_str = "[" + ",".join(map(str, query_embedding)) + "]"
        results = []
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, doc_id, content, (1.0 - (embedding <=> %s::vector)) AS score
                FROM intellisupport.chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (emb_str, emb_str, top_k)
            )
            rows = cur.fetchall()
            for row in rows:
                results.append(RetrievedChunk(
                    chunk_id=row[0],
                    doc_id=row[1],
                    content=row[2],
                    score=float(row[3]),
                    retrieval_method="vector"
                ))
        return results

    def similarity_search_with_threshold(self, query_embedding: list[float], top_k: int = 5, threshold: float = 0.75) -> list[RetrievedChunk]:
        emb_str = "[" + ",".join(map(str, query_embedding)) + "]"
        results = []
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, doc_id, content, (1.0 - (embedding <=> %s::vector)) AS score
                FROM intellisupport.chunks
                WHERE (1.0 - (embedding <=> %s::vector)) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (emb_str, emb_str, threshold, emb_str, top_k)
            )
            rows = cur.fetchall()
            for row in rows:
                results.append(RetrievedChunk(
                    chunk_id=row[0],
                    doc_id=row[1],
                    content=row[2],
                    score=float(row[3]),
                    retrieval_method="vector"
                ))
        return results
