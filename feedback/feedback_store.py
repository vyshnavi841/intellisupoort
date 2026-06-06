from uuid import uuid4
import logging
from pydantic import BaseModel

logger = logging.getLogger(__name__)

class FeedbackSummary(BaseModel):
    response_id: str
    avg_rating: float
    total_count: int

class FeedbackStore:
    def __init__(self, conn):
        self.conn = conn

    def store_feedback(self, response_id: str, rating: int, comment: str = None) -> str:
        if not (1 <= rating <= 5):
            raise ValueError(f"Rating must be between 1 and 5, got {rating}")
            
        feedback_id = f"fb_{uuid4().hex[:8]}"
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO intellisupport.feedback (feedback_id, response_id, rating, comment, created_at)
                VALUES (%s, %s, %s, %s, NOW());
                """,
                (feedback_id, response_id, rating, comment)
            )
            self.conn.commit()
        logger.info(f"Stored feedback {feedback_id} for response {response_id} with rating {rating}")
        return feedback_id

    def get_feedback_summary(self, response_id: str) -> FeedbackSummary:
        avg_rating = 0.0
        total_count = 0
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT AVG(rating), COUNT(rating)
                FROM intellisupport.feedback
                WHERE response_id = %s;
                """,
                (response_id,)
            )
            row = cur.fetchone()
            if row and row[1] > 0:
                avg_rating = float(row[0])
                total_count = int(row[1])
                
        return FeedbackSummary(
            response_id=response_id,
            avg_rating=avg_rating,
            total_count=total_count
        )

    def get_low_rated_responses(self, threshold: float = 2.5, limit: int = 10) -> list[dict]:
        results = []
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT f.response_id, r.query_id, AVG(f.rating) AS avg_rating, COUNT(f.rating) AS feedback_count
                FROM intellisupport.feedback f
                JOIN intellisupport.responses r ON f.response_id = r.response_id
                GROUP BY f.response_id, r.query_id
                HAVING AVG(f.rating) < %s
                ORDER BY avg_rating ASC
                LIMIT %s;
                """,
                (threshold, limit)
            )
            rows = cur.fetchall()
            for row in rows:
                results.append({
                    "response_id": row[0],
                    "query_id": row[1],
                    "avg_rating": float(row[2]),
                    "feedback_count": int(row[3])
                })
        return results
