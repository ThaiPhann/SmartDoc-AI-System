import logging
from dataclasses import dataclass, field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

MAX_HOPS = 3


@dataclass
class HopResult:
    hop_number: int
    query_used: str
    docs_retrieved: list[Document]
    partial_answer: str


@dataclass
class MultiHopResult:
    hops: list[HopResult] = field(default_factory=list)
    all_docs: list[Document] = field(default_factory=list)
    final_query: str = ""

    def add_hop(self, hop: HopResult):
        self.hops.append(hop)
        existing = {d.page_content for d in self.all_docs}
        for doc in hop.docs_retrieved:
            if doc.page_content not in existing:
                self.all_docs.append(doc)
                existing.add(doc.page_content)

    @property
    def total_hops(self) -> int:
        return len(self.hops)

    @property
    def combined_context(self) -> str:
        return "\n\n---\n\n".join(
            f"[Source {i+1}]\n{doc.page_content}"
            for i, doc in enumerate(self.all_docs)
        )


def run_multi_hop_retrieval(
    original_question: str,
    rewritten_query: str,
    retriever,
    llm,
    needs_more_info: bool = False,
) -> MultiHopResult:
    """
    Iterative multi-hop retrieval — tối đa MAX_HOPS vòng.

    - Vòng 1: Retrieve với rewritten_query
    - Vòng 2+: Chỉ chạy nếu needs_more_info=True,
               sinh follow-up query từ partial answer
    """
    from core.rag_pipeline import re_rank_documents

    result = MultiHopResult(final_query=rewritten_query)
    current_query = rewritten_query
    partial_answer = ""

    for hop_num in range(1, MAX_HOPS + 1):
        logger.info(f"[Hop {hop_num}/{MAX_HOPS}] Query: {current_query}")

        try:
            docs = retriever.invoke(current_query)
        except Exception as e:
            logger.warning(f"Retriever failed at hop {hop_num}: {e}")
            break

        if not docs:
            logger.info(f"[Hop {hop_num}] No docs retrieved, stopping.")
            break

         # ── Re-rank documents using Cross-Encoder ───────────────────────
        reranked_docs = re_rank_documents(original_question, docs, top_k=5, device="cpu")

        context_snippet = "\n".join(d.page_content[:300] for d in docs[:3])
        partial_answer = context_snippet[:300]

        result.add_hop(HopResult(
            hop_number=hop_num,
            query_used=current_query,
            docs_retrieved=reranked_docs,
            partial_answer=partial_answer,
        ))

        # Dừng sớm nếu không cần thêm hop
        if hop_num >= MAX_HOPS:
            break
        if hop_num == 1 and not needs_more_info:
            break

        # Sinh follow-up query
        followup = _generate_followup_query(original_question, partial_answer, llm)

        if followup.strip().lower() == current_query.strip().lower():
            logger.info(f"[Hop {hop_num}] Follow-up identical, stopping.")
            break

        current_query = followup
        result.final_query = current_query

    logger.info(
        f"Multi-hop done: {result.total_hops} hop(s), "
        f"{len(result.all_docs)} unique docs."
    )
    return result


def _generate_followup_query(original_question: str, partial_answer: str, llm) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("human",
         'Based on partial info: "{partial_answer}"\n'
         'Original question: "{original_question}"\n'
         "Write a focused follow-up search query (max 15 words). "
         "Return ONLY the query, no explanation."),
    ])
    try:
        result = (prompt | llm).invoke({
            "partial_answer": partial_answer,
            "original_question": original_question,
        })
        return (result.content if hasattr(result, "content") else str(result)).strip()
    except Exception as e:
        logger.warning(f"Follow-up query failed: {e}")
        return original_question