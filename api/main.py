import psycopg2
from psycopg2.pool import ThreadedConnectionPool
from uuid import uuid4
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends


from config import settings
from api.schemas import (
    QueryRequest,
    QueryResponse,
    EvaluateResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse
)
from retrieval.vector_store import VectorStore
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from classification.intent_classifier import IntentClassifier
from ingestion.embedder import Embedder
from generation.prompt_builder import PromptBuilder
from generation.response_generator import ResponseGenerator
from evaluation.faithfulness import FaithfulnessEvaluator
from evaluation.relevance import RelevanceEvaluator
from evaluation.evaluator import PipelineEvaluator
from feedback.feedback_store import FeedbackStore, FeedbackSummary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing database connection pool...")
    try:
        db_pool = ThreadedConnectionPool(
            minconn=1,
            maxconn=20,
            dsn=settings.database_url
        )
        # Test connection & ensure vector extension is loaded
        conn = db_pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
            # Warm up BM25 Cache
            _ = BM25Retriever(conn)
        finally:
            db_pool.putconn(conn)
    except Exception as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        raise e
        
    app.state.db_pool = db_pool
    
    app.state.classifier = IntentClassifier()
    app.state.embedder = Embedder()
    app.state.prompt_builder = PromptBuilder()
    app.state.generator = ResponseGenerator()
    
    app.state.faithfulness_evaluator = FaithfulnessEvaluator()
    app.state.relevance_evaluator = RelevanceEvaluator()
    
    logger.info("IntelliSupport platform successfully initialized.")
    yield
    
    logger.info("Closing database connection pool...")
    db_pool.closeall()

app = FastAPI(title="IntelliSupport", version="1.0.0", lifespan=lifespan)

def get_db():
    conn = app.state.db_pool.getconn()
    try:
        yield conn
    finally:
        app.state.db_pool.putconn(conn)


@app.post("/query", response_model=QueryResponse)
def execute_query(request: QueryRequest, conn=Depends(get_db)):
    classifier = app.state.classifier
    embedder = app.state.embedder
    prompt_builder = app.state.prompt_builder
    generator = app.state.generator
    
    # Request-scoped database-dependent retrievers
    vector_store = VectorStore(conn)
    bm25_retriever = BM25Retriever(conn)
    hybrid_retriever = HybridRetriever(vector_store, bm25_retriever, settings.hybrid_alpha)
    
    query = request.query
    top_k = request.top_k
    
    try:
        # 1. Classify intent
        intent_res = classifier.classify(query)
        query_id = f"qry_{uuid4().hex[:8]}"
        
        # 2. Embed query
        emb = embedder.embed_text(query)
        
        # 3. Retrieve chunks
        bm25_retriever.rebuild_index(conn)
        
        retrieved = hybrid_retriever.retrieve_with_reranking(query, emb, top_k=top_k)
        retrieved_chunk_ids = [chunk.chunk_id for chunk in retrieved]
        
        # 4. Construct prompts
        if not retrieved:
            messages = prompt_builder.build_clarification_prompt(query, intent_res)
            fallback_messages = messages
        else:
            messages = prompt_builder.build_rag_prompt(query, retrieved, intent_res)
            fallback_messages = prompt_builder.build_clarification_prompt(query, intent_res)
            
        # 5. Generate grounded response
        gen_resp = generator.generate_with_fallback(messages, fallback_messages)
        response_id = f"rsp_{uuid4().hex[:8]}"
        
        # 6. Save query and response to DB
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO intellisupport.queries (query_id, raw_query, intent, intent_confidence, created_at)
                VALUES (%s, %s, %s, %s, NOW());
                """,
                (query_id, query, intent_res.intent, intent_res.confidence)
            )
            cur.execute(
                """
                INSERT INTO intellisupport.responses (response_id, query_id, response_text, retrieved_chunk_ids, created_at)
                VALUES (%s, %s, %s, %s, NOW());
                """,
                (response_id, query_id, gen_resp.response_text, retrieved_chunk_ids)
            )
            conn.commit()
            
        return QueryResponse(
            query_id=query_id,
            response_id=response_id,
            response_text=gen_resp.response_text,
            intent=intent_res.intent,
            intent_confidence=intent_res.confidence,
            retrieved_chunk_ids=retrieved_chunk_ids,
            faithfulness_score=None,
            relevance_score=None
        )
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.error(f"Error executing query: {e}")
        raise HTTPException(status_code=500, detail=f"Query execution failed: {str(e)}")

@app.post("/evaluate/{response_id}", response_model=EvaluateResponse)
def evaluate_response_id(response_id: str, conn=Depends(get_db)):
    evaluator = PipelineEvaluator(
        app.state.faithfulness_evaluator,
        app.state.relevance_evaluator,
        conn
    )
    
    try:
        # Load query_id associated with response_id
        query_id = None
        with conn.cursor() as cur:
            cur.execute(
                "SELECT query_id FROM intellisupport.responses WHERE response_id = %s;",
                (response_id,)
            )
            row = cur.fetchone()
            if row:
                query_id = row[0]
                
        if not query_id:
            raise HTTPException(status_code=404, detail=f"Response ID '{response_id}' not found.")
            
        report = evaluator.evaluate_response(query_id, response_id)
        
        return EvaluateResponse(
            response_id=response_id,
            faithfulness_score=report.faithfulness_score,
            relevance_score=report.relevance_score,
            combined_score=report.combined_score
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error evaluating response: {e}")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")

@app.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(request: FeedbackRequest, conn=Depends(get_db)):
    feedback_store = FeedbackStore(conn)
    try:
        feedback_id = feedback_store.store_feedback(
            response_id=request.response_id,
            rating=request.rating,
            comment=request.comment
        )
        return FeedbackResponse(
            feedback_id=feedback_id,
            message="Feedback recorded"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error storing feedback: {e}")
        raise HTTPException(status_code=500, detail=f"Feedback storage failed: {str(e)}")

@app.get("/feedback/summary/{response_id}", response_model=FeedbackSummary)
def get_feedback_summary(response_id: str, conn=Depends(get_db)):
    feedback_store = FeedbackStore(conn)
    try:
        summary = feedback_store.get_feedback_summary(response_id)
        return summary
    except Exception as e:
        logger.error(f"Error loading feedback summary: {e}")
        raise HTTPException(status_code=500, detail=f"Feedback summary query failed: {str(e)}")

@app.get("/health", response_model=HealthResponse)
def check_health(conn=Depends(get_db)):
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM intellisupport.chunks;")
            row = cur.fetchone()
            count = row[0] if row else 0
        return HealthResponse(
            status="ok",
            db_connected=True,
            chunks_indexed=count
        )
    except Exception as e:
        logger.error(f"Health check DB connection failed: {e}")
        return HealthResponse(
            status="error",
            db_connected=False,
            chunks_indexed=0
        )

