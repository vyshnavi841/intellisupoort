import json
import logging
from typing import List
from pydantic import BaseModel
from openai import OpenAI
from config import settings, get_openai_client

logger = logging.getLogger(__name__)

ALLOWED_INTENTS = {
    "billing",
    "technical_issue",
    "feature_request",
    "integration",
    "account_management",
    "data_and_export",
    "general_inquiry"
}

class IntentResult(BaseModel):
    intent: str        # one of the 7 labels
    confidence: float  # 0.0 to 1.0

class IntentClassifier:
    def __init__(self, model: str = None):
        self.model = model or settings.generation_model
        self.client = get_openai_client()


    def classify(self, query: str) -> IntentResult:
        if settings.mock_openai:
            q_lower = query.lower()
            if any(k in q_lower for k in ["billing", "price", "pricing", "plan", "cancel", "refund", "subscription", "stripe"]):
                return IntentResult(intent="billing", confidence=0.95)
            elif any(k in q_lower for k in ["crash", "error", "bug", "fail", "slow", "broken", "issue"]):
                return IntentResult(intent="technical_issue", confidence=0.95)
            elif any(k in q_lower for k in ["feature", "request", "roadmap", "template", "workflow"]):
                return IntentResult(intent="feature_request", confidence=0.95)
            elif any(k in q_lower for k in ["slack", "github", "jira", "connect", "integrate"]):
                return IntentResult(intent="integration", confidence=0.95)
            elif any(k in q_lower for k in ["login", "password", "permission", "member", "2fa", "two-factor", "role"]):
                return IntentResult(intent="account_management", confidence=0.95)
            elif any(k in q_lower for k in ["export", "backup", "data", "retention", "archive"]):
                return IntentResult(intent="data_and_export", confidence=0.95)
            else:
                return IntentResult(intent="general_inquiry", confidence=0.90)

        system_prompt = (
            "You are a helpful customer support intent classifier for 'Nexora' (a B2B project management tool).\n"
            "Classify the incoming customer query into exactly one of the following 7 categories:\n\n"
            "- billing: Questions about pricing, invoices, plans, refunds\n"
            "- technical_issue: Bugs, errors, crashes, unexpected behavior\n"
            "- feature_request: Asking about features, capabilities, roadmap\n"
            "- integration: Questions about third-party integrations (e.g. Slack, GitHub, Jira)\n"
            "- account_management: Login, permissions, team members, 2FA\n"
            "- data_and_export: Exports, backups, data management\n"
            "- general_inquiry: Anything that does not fit the above\n\n"
            "You MUST respond with a JSON object containing the fields 'intent' and 'confidence'.\n"
            "The 'intent' field must be one of the exact string labels listed above.\n"
            "The 'confidence' field must be a float between 0.0 and 1.0.\n"
            "Example response:\n"
            '{"intent": "billing", "confidence": 0.95}'
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Query: {query}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            intent = data.get("intent")
            confidence = float(data.get("confidence", 0.0))
            
            if intent not in ALLOWED_INTENTS:
                logger.warning(f"Classified intent '{intent}' not in allowed list. Falling back.")
                return IntentResult(intent="general_inquiry", confidence=0.0)
                
            return IntentResult(intent=intent, confidence=confidence)
            
        except Exception as e:
            logger.error(f"Failed to classify query intent: {e}")
            return IntentResult(intent="general_inquiry", confidence=0.0)

    def classify_batch(self, queries: list[str]) -> list[IntentResult]:
        return [self.classify(q) for q in queries]
