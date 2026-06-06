import re
import logging
import json
from typing import Optional, List
from pydantic import BaseModel

logger = logging.getLogger(__name__)

class Document(BaseModel):
    doc_id: str
    title: str
    content: str
    source_url: Optional[str] = None
    metadata: dict = {}

class DocumentLoader:
    def load_from_dict(self, data: dict) -> Document:
        doc_id = data.get("doc_id")
        if not doc_id or not isinstance(doc_id, str) or not re.match(r"^doc_\d{3}$", doc_id):
            raise ValueError(f"doc_id must match the pattern '^doc_\\d{{3}}$', got: {doc_id}")
            
        content = data.get("content")
        if not content or not isinstance(content, str) or not content.strip():
            raise ValueError("content must not be empty or whitespace-only")
            
        title = data.get("title")
        if not title or not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a non-empty string")
            
        return Document(
            doc_id=doc_id,
            title=title,
            content=content,
            source_url=data.get("source_url"),
            metadata=data.get("metadata", {}) or {}
        )

    def load_batch(self, data_list: list[dict]) -> list[Document]:
        documents = []
        for item in data_list:
            try:
                doc = self.load_from_dict(item)
                documents.append(doc)
            except Exception as e:
                logger.warning(f"Skipping document due to validation failure: {e}")
        return documents

    def save_to_db(self, documents: list[Document], conn) -> int:
        if not documents:
            return 0
            
        count = 0
        with conn.cursor() as cur:
            for doc in documents:
                cur.execute(
                    """
                    INSERT INTO intellisupport.documents (doc_id, title, source_url, content, metadata, updated_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (doc_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_url = EXCLUDED.source_url,
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW();
                    """,
                    (doc.doc_id, doc.title, doc.source_url, doc.content, json.dumps(doc.metadata))
                )
                count += 1
            conn.commit()
        return count
