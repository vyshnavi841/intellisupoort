import time
import logging
import json
from typing import List
from openai import OpenAI
from config import settings, get_openai_client
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

class EmbeddingError(Exception):
    """Raised when embedding API calls fail after retries."""
    pass

class Embedder:
    def __init__(self, model: str = None, batch_size: int = 100):
        self.model = model or settings.embedding_model
        self.batch_size = batch_size
        self.client = get_openai_client()


    def _mock_embedding(self, text: str) -> list[float]:
        import hashlib
        import random
        h = hashlib.sha256(text.encode('utf-8')).digest()
        rng = random.Random(h)
        vec = [rng.uniform(-1.0, 1.0) for _ in range(1536)]
        norm = sum(x*x for x in vec) ** 0.5
        return [x/norm for x in vec]

    def embed_text(self, text: str) -> list[float]:
        if settings.mock_openai:
            return self._mock_embedding(text)
            
        attempts = 4
        sleep_times = [1, 2, 4]
        for attempt in range(attempts):
            try:
                response = self.client.embeddings.create(
                    input=text,
                    model=self.model
                )
                return response.data[0].embedding
            except Exception as e:
                logger.warning(f"Embedding attempt {attempt + 1} failed: {e}")
                if attempt < len(sleep_times):
                    time.sleep(sleep_times[attempt])
                else:
                    raise EmbeddingError(f"Embedding failed after {attempts - 1} retries: {e}")
        raise EmbeddingError("Embedding failed due to unexpected flow")

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
            
        if settings.mock_openai:
            return [self._mock_embedding(t) for t in texts]
            
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            attempts = 4
            sleep_times = [1, 2, 4]
            batch_embeddings = None
            
            for attempt in range(attempts):
                try:
                    response = self.client.embeddings.create(
                        input=batch,
                        model=self.model
                    )
                    batch_embeddings = [item.embedding for item in response.data]
                    break
                except Exception as e:
                    logger.warning(f"Embedding batch attempt {attempt + 1} failed: {e}")
                    if attempt < len(sleep_times):
                        time.sleep(sleep_times[attempt])
                    else:
                        raise EmbeddingError(f"Embedding batch failed after {attempts - 1} retries: {e}")
            
            if batch_embeddings is None:
                raise EmbeddingError("Embedding batch failed to retrieve embeddings")
            embeddings.extend(batch_embeddings)
            
        return embeddings

    def embed_and_store_chunks(self, chunks: list[Chunk], conn) -> int:
        if not chunks:
            return 0
            
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_batch(texts)
        
        count = 0
        with conn.cursor() as cur:
            for chunk, emb in zip(chunks, embeddings):
                # Format embedding vector as a string representation of list: [x1, x2, ...]
                emb_str = "[" + ",".join(map(str, emb)) + "]"
                cur.execute(
                    """
                    INSERT INTO intellisupport.chunks (chunk_id, doc_id, content, chunk_index, token_count, embedding, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s::vector, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        token_count = EXCLUDED.token_count,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata;
                    """,
                    (chunk.chunk_id, chunk.doc_id, chunk.content, chunk.chunk_index, chunk.token_count, emb_str, json.dumps(chunk.metadata))
                )
                count += 1
            conn.commit()
        return count
