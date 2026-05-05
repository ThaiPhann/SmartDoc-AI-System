import json
import re
import logging
from dataclasses import dataclass
from langchain_core.prompts import ChatPromptTemplate
from core.llm_engine import get_llm

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    relevance_score: float    # Context có liên quan câu hỏi không? (0–1)
    support_score: float      # Answer có được hỗ trợ bởi context không? (0–1)
    confidence_score: float   # Tổng hợp (0–1)
    is_sufficient: bool       # True nếu confidence >= threshold
    reasoning: str            # Giải thích ngắn
    needs_retry: bool         # True nếu cần retry


EVALUATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a strict RAG quality evaluator.
Evaluate the given question, retrieved context, and generated answer.

Respond ONLY with a valid JSON object — no explanation, no markdown, no extra text.

JSON format:
{{
  "relevance_score": <float 0.0-1.0>,
  "support_score": <float 0.0-1.0>,
  "confidence_score": <float 0.0-1.0>,
  "reasoning": "<one sentence>",
  "needs_more_info": <true/false>
}}

Scoring guide:
- relevance_score: How relevant is the context to the question?
- support_score: How well does the context support the answer?
- confidence_score: Overall confidence (weighted average)
- needs_more_info: true if more retrieval would significantly improve the answer
"""),
    ("human",
     """Question: {question}

Retrieved Context:
{context}

Generated Answer:
{answer}

Evaluate now:"""),
])


def evaluate_answer(
    question: str,
    context: str,
    answer: str,
    threshold: float = 0.65,
) -> EvaluationResult:
    """
    Dùng LLM tự đánh giá chất lượng câu trả lời.
    Luôn trả về EvaluationResult — không bao giờ raise exception.
    """
    llm = get_llm()
    chain = EVALUATION_PROMPT | llm

    try:
        raw = chain.invoke({
            "question": question,
            "context": context[:3000],
            "answer": answer,
        })

        raw_text = raw.content if hasattr(raw, "content") else str(raw)

        # Tìm JSON block đầu tiên trong response
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON in response: {raw_text[:200]}")

        data = json.loads(match.group())

        relevance  = float(data.get("relevance_score", 0.5))
        support    = float(data.get("support_score", 0.5))
        confidence = float(data.get("confidence_score", (relevance + support) / 2))
        reasoning  = data.get("reasoning", "No reasoning provided.")
        needs_more = bool(data.get("needs_more_info", False))

        return EvaluationResult(
            relevance_score=relevance,
            support_score=support,
            confidence_score=confidence,
            is_sufficient=confidence >= threshold,
            reasoning=reasoning,
            needs_retry=needs_more or confidence < threshold,
        )

    except Exception as e:
        logger.warning(f"Evaluator failed, using default scores. Error: {e}")
        return EvaluationResult(
            relevance_score=0.5,
            support_score=0.5,
            confidence_score=0.5,
            is_sufficient=False,
            reasoning=f"Evaluation failed: {e}",
            needs_retry=True,
        )