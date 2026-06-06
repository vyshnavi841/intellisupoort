import logging
from pydantic import BaseModel
from evaluation.faithfulness import FaithfulnessEvaluator, FaithfulnessResult
from evaluation.relevance import RelevanceEvaluator, RelevanceResult
from retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

class EvaluationReport(BaseModel):
    query_id: str
    response_id: str
    faithfulness_score: float
    relevance_score: float
    combined_score: float

class BenchmarkReport(BaseModel):
    total_cases: int
    avg_faithfulness: float
    avg_relevance: float
    avg_combined: float
    retrieval_hit_rate: float
    intent_accuracy: float

class PipelineEvaluator:
    def __init__(self, faithfulness_evaluator: FaithfulnessEvaluator, relevance_evaluator: RelevanceEvaluator, conn):
        self.faithfulness_evaluator = faithfulness_evaluator
        self.relevance_evaluator = relevance_evaluator
        self.conn = conn

    def evaluate_response(self, query_id: str, response_id: str) -> EvaluationReport:
        raw_query = ""
        response_text = ""
        retrieved_chunk_ids = []
        
        # 1. Load response and query from database
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT response_text, retrieved_chunk_ids FROM intellisupport.responses WHERE response_id = %s;",
                (response_id,)
            )
            resp_row = cur.fetchone()
            if resp_row:
                response_text = resp_row[0]
                retrieved_chunk_ids = resp_row[1] or []
                
            cur.execute(
                "SELECT raw_query FROM intellisupport.queries WHERE query_id = %s;",
                (query_id,)
            )
            query_row = cur.fetchone()
            if query_row:
                raw_query = query_row[0]
                
        # 2. Load the actual chunk contents
        retrieved_chunks = []
        if retrieved_chunk_ids:
            with self.conn.cursor() as cur:
                cur.execute(
                    "SELECT chunk_id, doc_id, content FROM intellisupport.chunks WHERE chunk_id = ANY(%s);",
                    (retrieved_chunk_ids,)
                )
                chunk_rows = cur.fetchall()
                # Create RetrievedChunk placeholders for evaluation
                for row in chunk_rows:
                    retrieved_chunks.append(RetrievedChunk(
                        chunk_id=row[0],
                        doc_id=row[1],
                        content=row[2],
                        score=1.0,
                        retrieval_method="hybrid"
                    ))
                    
        # 3. Evaluate faithfulness and relevance
        faith_res = self.faithfulness_evaluator.evaluate(response_text, retrieved_chunks)
        rel_res = self.relevance_evaluator.evaluate(raw_query, retrieved_chunks)
        
        # 4. Update the responses table with scores
        with self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE intellisupport.responses
                SET faithfulness_score = %s, relevance_score = %s
                WHERE response_id = %s;
                """,
                (faith_res.faithfulness_score, rel_res.relevance_score, response_id)
            )
            self.conn.commit()
            
        combined = (faith_res.faithfulness_score + rel_res.relevance_score) / 2.0
        
        return EvaluationReport(
            query_id=query_id,
            response_id=response_id,
            faithfulness_score=faith_res.faithfulness_score,
            relevance_score=rel_res.relevance_score,
            combined_score=combined
        )

    def run_benchmark(self, test_cases: list[dict]) -> BenchmarkReport:
        from classification.intent_classifier import IntentClassifier
        from ingestion.embedder import Embedder
        from retrieval.vector_store import VectorStore
        from retrieval.bm25_retriever import BM25Retriever
        from retrieval.hybrid_retriever import HybridRetriever
        from generation.prompt_builder import PromptBuilder
        from generation.response_generator import ResponseGenerator
        
        # Instantiate dependencies
        classifier = IntentClassifier()
        embedder = Embedder()
        v_store = VectorStore(self.conn)
        bm25 = BM25Retriever(self.conn)
        retriever = HybridRetriever(v_store, bm25)
        prompt_builder = PromptBuilder()
        generator = ResponseGenerator()
        
        total_cases = len(test_cases)
        total_faithfulness = 0.0
        total_relevance = 0.0
        total_hits = 0
        correct_intents = 0
        
        for case in test_cases:
            query = case["query"]
            expected_doc_ids = case["expected_doc_ids"]
            expected_intent = case["expected_intent"]
            
            # Classify
            intent_res = classifier.classify(query)
            if intent_res.intent == expected_intent:
                correct_intents += 1
                
            # Embed
            emb = embedder.embed_text(query)
            
            # Retrieve
            retrieved = retriever.retrieve_with_reranking(query, emb, top_k=5)
            
            # Hit check
            hit = any(chunk.doc_id in expected_doc_ids for chunk in retrieved)
            if hit:
                total_hits += 1
                
            # Generate RAG or Clarification
            if not retrieved:
                messages = prompt_builder.build_clarification_prompt(query, intent_res)
                fallback_messages = messages
            else:
                messages = prompt_builder.build_rag_prompt(query, retrieved, intent_res)
                fallback_messages = prompt_builder.build_clarification_prompt(query, intent_res)
                
            gen_resp = generator.generate_with_fallback(messages, fallback_messages)
            
            # Evaluate
            faith_res = self.faithfulness_evaluator.evaluate(gen_resp.response_text, retrieved)
            rel_res = self.relevance_evaluator.evaluate(query, retrieved)
            
            total_faithfulness += faith_res.faithfulness_score
            total_relevance += rel_res.relevance_score
            
        avg_faith = total_faithfulness / total_cases if total_cases > 0 else 0.0
        avg_rel = total_relevance / total_cases if total_cases > 0 else 0.0
        avg_comb = (avg_faith + avg_rel) / 2.0
        hit_rate = total_hits / total_cases if total_cases > 0 else 0.0
        intent_acc = correct_intents / total_cases if total_cases > 0 else 0.0
        
        return BenchmarkReport(
            total_cases=total_cases,
            avg_faithfulness=avg_faith,
            avg_relevance=avg_rel,
            avg_combined=avg_comb,
            retrieval_hit_rate=hit_rate,
            intent_accuracy=intent_acc
        )
