import unittest
import time
from core.rag_pipeline import get_bi_encoder_results, re_rank_documents, compare_bi_vs_cross_encoder

class TestRerankQ9(unittest.TestCase):
    def setUp(self):
        # Một truy vấn mẫu, bạn có thể thay đổi cho phù hợp với dữ liệu của bạn
        self.query = "What is latency optimization?"
        self.top_k = 8
        self.rerank_k = 3
        self.device = "cpu"

    def test_bi_encoder_results(self):
        docs = get_bi_encoder_results(self.query, top_k=self.top_k)
        self.assertIsInstance(docs, list)
        self.assertGreaterEqual(len(docs), 1)
        print("Bi-encoder results:")
        for doc in docs:
            print(doc.page_content[:80])

    def test_cross_encoder_rerank(self):
        docs = get_bi_encoder_results(self.query, top_k=self.top_k)
        reranked = re_rank_documents(self.query, docs, top_k=self.rerank_k, device=self.device)
        self.assertIsInstance(reranked, list)
        self.assertLessEqual(len(reranked), self.rerank_k)
        print("Cross-encoder reranked results:")
        for doc in reranked:
            print(doc.page_content[:80])

    def test_compare_bi_vs_cross_encoder(self):
        result = compare_bi_vs_cross_encoder(self.query, top_k=self.top_k, rerank_k=self.rerank_k, device=self.device)
        self.assertIn("bi_encoder", result)
        self.assertIn("cross_encoder", result)
        self.assertIsInstance(result["bi_encoder"], list)
        self.assertIsInstance(result["cross_encoder"], list)
        print("\nBi-encoder vs Cross-encoder:")
        print("Bi-encoder:")
        for doc in result["bi_encoder"]:
            print(doc[:80])
        print("Cross-encoder:")
        for doc in result["cross_encoder"]:
            print(doc[:80])

    def test_latency(self):
        start = time.time()
        docs = get_bi_encoder_results(self.query, top_k=self.top_k)
        mid = time.time()
        reranked = re_rank_documents(self.query, docs, top_k=self.rerank_k, device=self.device)
        end = time.time()
        print(f"Bi-encoder latency: {mid-start:.3f}s | Cross-encoder latency: {end-mid:.3f}s")

if __name__ == "__main__":
    unittest.main()
