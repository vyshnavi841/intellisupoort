from typing import List
from pydantic import BaseModel

class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    content: str
    chunk_index: int
    token_count: int
    metadata: dict = {}

class DocumentChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, document: "Document") -> list[Chunk]:
        # Split text by whitespace to tokenize
        words = document.content.split()
        if not words:
            return []
            
        chunks = []
        chunk_index = 0
        start = 0
        
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            content = " ".join(chunk_words)
            token_count = len(chunk_words)
            
            chunk_id = f"chunk_{document.doc_id}_{chunk_index}"
            
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                content=content,
                chunk_index=chunk_index,
                token_count=token_count,
                metadata=document.metadata.copy()
            ))
            
            if end == len(words):
                break
                
            # Slide window back by chunk_overlap, ensure we advance at least 1 word
            next_start = end - self.chunk_overlap
            if next_start <= start:
                start = start + 1
            else:
                start = next_start
                
            chunk_index += 1
            
        return chunks

    def chunk_batch(self, documents: list["Document"]) -> list[Chunk]:
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
