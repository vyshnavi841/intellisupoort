import pytest
import psycopg2
from config import settings
from evaluation.faithfulness import FaithfulnessEvaluator
from evaluation.relevance import RelevanceEvaluator
from evaluation.evaluator import PipelineEvaluator
from retrieval.vector_store import RetrievedChunk

BENCHMARK_TEST_CASES = [
    {
        "query": "How do I add a new member to my team?",
        "expected_doc_ids": ["doc_002"],
        "expected_intent": "account_management"
    },
    {
        "query": "What happens if I cancel my subscription?",
        "expected_doc_ids": ["doc_003"],
        "expected_intent": "billing"
    },
    {
        "query": "How do I connect Nexora to Slack?",
        "expected_doc_ids": ["doc_004"],
        "expected_intent": "integration"
    },
    {
        "query": "I forgot my password and can't log in",
        "expected_doc_ids": ["doc_008", "doc_002"],
        "expected_intent": "account_management"
    },
    {
        "query": "How do I export my project data as CSV?",
        "expected_doc_ids": ["doc_007"],
        "expected_intent": "data_and_export"
    },
    {
        "query": "The webhook I set up isn't receiving any events",
        "expected_doc_ids": ["doc_009"],
        "expected_intent": "technical_issue"
    },
    {
        "query": "Can I use custom templates for new projects?",
        "expected_doc_ids": ["doc_005"],
        "expected_intent": "feature_request"
    },
    {
        "query": "How do I enable two-factor authentication for my account?",
        "expected_doc_ids": ["doc_008"],
        "expected_intent": "account_management"
    }
]

@pytest.fixture(scope="module")
def conn():
    connection = psycopg2.connect(settings.database_url)
    yield connection
    connection.close()

@pytest.fixture(scope="module")
def faithfulness_evaluator():
    return FaithfulnessEvaluator()

@pytest.fixture(scope="module")
def relevance_evaluator():
    return RelevanceEvaluator()

@pytest.fixture(scope="module")
def pipeline_evaluator(faithfulness_evaluator, relevance_evaluator, conn):
    return PipelineEvaluator(faithfulness_evaluator, relevance_evaluator, conn)

def test_faithfulness_score_range(faithfulness_evaluator):
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_doc_001_0",
            doc_id="doc_001",
            content="Nexora is a cloud-based project management tool.",
            score=0.9,
            retrieval_method="vector"
        )
    ]
    response = "Nexora is a tool running in the cloud for managing projects."
    res = faithfulness_evaluator.evaluate(response, chunks)
    assert 0.0 <= res.faithfulness_score <= 1.0

def test_relevance_score_range(relevance_evaluator):
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_doc_001_0",
            doc_id="doc_001",
            content="Nexora is a cloud-based project management tool.",
            score=0.9,
            retrieval_method="vector"
        )
    ]
    res = relevance_evaluator.evaluate("What is Nexora?", chunks)
    assert 0.0 <= res.relevance_score <= 1.0

def test_benchmark_metrics(pipeline_evaluator):
    # Runs the full benchmark on the defined BENCHMARK_TEST_CASES
    report = pipeline_evaluator.run_benchmark(BENCHMARK_TEST_CASES)
    
    # Assertions mapped to specific score targets
    assert report.retrieval_hit_rate >= 0.6, f"Retrieval hit rate was {report.retrieval_hit_rate:.2f}, expected >= 0.6"
    assert report.intent_accuracy >= 0.75, f"Intent accuracy was {report.intent_accuracy:.2f}, expected >= 0.75"
    assert report.avg_faithfulness >= 0.6, f"Average faithfulness was {report.avg_faithfulness:.2f}, expected >= 0.6"
    
    print(f"Benchmark results: Hit Rate={report.retrieval_hit_rate:.2f}, "
          f"Intent Acc={report.intent_accuracy:.2f}, Faithfulness={report.avg_faithfulness:.2f}, "
          f"Relevance={report.avg_relevance:.2f}")
