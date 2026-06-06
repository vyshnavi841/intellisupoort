import pytest
from ingestion.loader import DocumentLoader, Document
from ingestion.chunker import DocumentChunker, Chunk
from ingestion.embedder import Embedder, EmbeddingError

def test_load_from_dict_valid():
    loader = DocumentLoader()
    data = {
        "doc_id": "doc_001",
        "title": "Getting Started with Nexora",
        "content": "This is the content of the getting started guide. Welcome to Nexora!",
        "source_url": "https://docs.nexora.com/getting-started",
        "metadata": {"category": "onboarding"}
    }
    doc = loader.load_from_dict(data)
    assert doc.doc_id == "doc_001"
    assert doc.title == "Getting Started with Nexora"
    assert doc.content == "This is the content of the getting started guide. Welcome to Nexora!"
    assert doc.source_url == "https://docs.nexora.com/getting-started"
    assert doc.metadata == {"category": "onboarding"}

def test_load_from_dict_invalid_doc_id():
    loader = DocumentLoader()
    data = {
        "doc_id": "document_1",
        "title": "Invalid doc id",
        "content": "Some content."
    }
    with pytest.raises(ValueError):
        loader.load_from_dict(data)

def test_load_from_dict_empty_content():
    loader = DocumentLoader()
    data = {
        "doc_id": "doc_001",
        "title": "Empty guide",
        "content": "   "
    }
    with pytest.raises(ValueError):
        loader.load_from_dict(data)

def test_chunk_document_chunk_ids():
    document = Document(
        doc_id="doc_001",
        title="Getting Started with Nexora",
        content="This is paragraph one of the guide. This is paragraph two of the guide. This is paragraph three."
    )
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=3)
    chunks = chunker.chunk_document(document)
    
    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk.chunk_id.startswith("chunk_doc_001_")

def test_chunk_overlap():
    content = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    document = Document(
        doc_id="doc_001",
        title="Overlap check",
        content=content
    )
    # chunk_size = 10 words, chunk_overlap = 3 words
    # Chunk 0: words 0 to 10
    # Next start: 10 - 3 = 7. Chunk 1 starts at index 7.
    # Shared words should be index 7, 8, 9 ("eight nine ten")
    chunker = DocumentChunker(chunk_size=10, chunk_overlap=3)
    chunks = chunker.chunk_document(document)
    
    assert len(chunks) >= 2
    words_c0 = chunks[0].content.split()
    words_c1 = chunks[1].content.split()
    
    # Overlap checking
    overlap_words = words_c0[-3:]
    start_words = words_c1[:3]
    assert overlap_words == start_words

def test_embed_text_shape():
    embedder = Embedder()
    emb = embedder.embed_text("Test embedding query.")
    assert isinstance(emb, list)
    assert len(emb) == 1536
    for val in emb:
        assert isinstance(val, float)
