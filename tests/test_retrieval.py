import pytest
import psycopg2
from config import settings
from ingestion.embedder import Embedder
from retrieval.vector_store import VectorStore
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever

@pytest.fixture(scope="module")
def conn():
    connection = psycopg2.connect(settings.database_url)
    yield connection
    connection.close()

@pytest.fixture(scope="module")
def vector_store(conn):
    return VectorStore(conn)

@pytest.fixture(scope="module")
def bm25_retriever(conn):
    return BM25Retriever(conn)

@pytest.fixture(scope="module")
def hybrid_retriever(vector_store, bm25_retriever):
    return HybridRetriever(vector_store, bm25_retriever, settings.hybrid_alpha)

@pytest.fixture(scope="module")
def sample_query_embedding():
    embedder = Embedder()
    return embedder.embed_text("billing invoice card update")

def test_vector_similarity_search_returns_k_results(vector_store, sample_query_embedding):
    results = vector_store.similarity_search(sample_query_embedding, top_k=5)
    assert len(results) == 5

def test_vector_similarity_scores_range(vector_store, sample_query_embedding):
    results = vector_store.similarity_search(sample_query_embedding, top_k=5)
    for res in results:
        assert 0.0 <= res.score <= 1.0

def test_bm25_search_returns_results(bm25_retriever):
    results = bm25_retriever.search("billing subscription", top_k=5)
    assert len(results) > 0

def test_bm25_keyword_relevance(bm25_retriever):
    results = bm25_retriever.search("two factor authentication", top_k=3)
    doc_ids = [res.doc_id for res in results]
    assert "doc_008" in doc_ids

def test_hybrid_retriever_score_range(hybrid_retriever, sample_query_embedding):
    results = hybrid_retriever.retrieve("billing invoice card update", sample_query_embedding, top_k=5)
    for res in results:
        assert 0.0 <= res.score <= 1.0

def test_hybrid_deduplication(hybrid_retriever, sample_query_embedding):
    results = hybrid_retriever.retrieve("billing invoice card update", sample_query_embedding, top_k=5)
    chunk_ids = [res.chunk_id for res in results]
    assert len(chunk_ids) == len(set(chunk_ids))
