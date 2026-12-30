import unittest

from src.rag import DocumentChat, chunk_text, tokenize, SAMPLE_DOCUMENTS


class TestRag(unittest.TestCase):
    def setUp(self):
        self.chat = DocumentChat()
        self.chat.add_documents(SAMPLE_DOCUMENTS)

    def test_chunking_overlaps_and_covers(self):
        chunks = chunk_text(" ".join(str(i) for i in range(100)),
                            chunk_words=40, overlap_words=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0].split()[-1] in chunks[1].split())

    def test_chunking_rejects_bad_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_words=10, overlap_words=10)

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the Leave Policy?"),
                         ["leave", "policy"])

    def test_retrieval_finds_relevant_document(self):
        hits = self.chat.search("annual leave days", top_k=1)
        self.assertEqual(hits[0].chunk.doc_id, "leave-policy.txt")
        self.assertGreater(hits[0].score, 0)

    def test_answer_is_cited(self):
        answer = self.chat.ask("How many days of annual leave?")
        self.assertIn("24 days", answer.text)
        self.assertIn("[leave-policy.txt:0]", answer.citations)

    def test_unknown_question_says_so(self):
        answer = self.chat.ask("quantum chromodynamics lattice gauge")
        self.assertEqual(answer.hits, [])
        self.assertIn("could not find", answer.text)

    def test_llm_hook_receives_context_and_citations(self):
        seen = {}

        def fake_generator(question, context):
            seen["context"] = context
            return "Employees get 24 days."

        answer = self.chat.ask("annual leave days", generator=fake_generator)
        self.assertIn("[leave-policy.txt:0]", seen["context"])
        self.assertIn("Sources:", answer.text)

    def test_empty_document_adds_no_chunks(self):
        chat = DocumentChat()
        self.assertEqual(chat.add_document("empty.txt", "   "), 0)
        self.assertEqual(chat.ask("anything").hits, [])


if __name__ == "__main__":
    unittest.main()
