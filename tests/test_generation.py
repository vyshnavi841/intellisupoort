import pytest
from classification.intent_classifier import IntentClassifier, IntentResult
from generation.prompt_builder import PromptBuilder
from generation.response_generator import ResponseGenerator, GeneratedResponse
from retrieval.vector_store import RetrievedChunk

@pytest.fixture(scope="module")
def classifier():
    return IntentClassifier()

@pytest.fixture(scope="module")
def prompt_builder():
    return PromptBuilder()

@pytest.fixture(scope="module")
def generator():
    return ResponseGenerator()

def test_classify_billing_intent(classifier):
    res = classifier.classify("How do I upgrade my subscription plan?")
    assert res.intent == "billing"

def test_classify_technical_intent(classifier):
    res = classifier.classify("The app keeps crashing when I open a project")
    assert res.intent == "technical_issue"

def test_classify_confidence_range(classifier):
    res = classifier.classify("Something arbitrary")
    assert 0.0 <= res.confidence <= 1.0

def test_build_rag_prompt_structure(prompt_builder):
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_doc_001_0",
            doc_id="doc_001",
            content="Nexora is a project management tool.",
            score=0.9,
            retrieval_method="vector"
        )
    ]
    intent = IntentResult(intent="general_inquiry", confidence=0.8)
    messages = prompt_builder.build_rag_prompt("What is Nexora?", chunks, intent)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

def test_prompt_contains_chunk_ids(prompt_builder):
    chunks = [
        RetrievedChunk(
            chunk_id="chunk_doc_008_2",
            doc_id="doc_008",
            content="Two-factor authentication is configured in security settings.",
            score=0.95,
            retrieval_method="vector"
        )
    ]
    intent = IntentResult(intent="account_management", confidence=0.9)
    messages = prompt_builder.build_rag_prompt("Where is 2FA?", chunks, intent)
    user_message = messages[1]["content"]
    assert "chunk_doc_008_2" in user_message

def test_generate_response_fields(generator, prompt_builder):
    # Test a simple prompt generation
    messages = [
        {"role": "system", "content": "You are a helpful support bot."},
        {"role": "user", "content": "Say hello to the customer."}
    ]
    res = generator.generate(messages)
    assert isinstance(res, GeneratedResponse)
    assert len(res.response_text) > 0
    assert res.total_tokens > 0
