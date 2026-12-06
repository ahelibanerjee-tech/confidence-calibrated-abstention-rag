"""
Tests for the query flow (pipeline.py). No PDFs, models or API key needed.

Run with:  python -m pytest test_pipeline.py   (or)   python test_pipeline.py
"""

from types import SimpleNamespace

from generator import AnswerGenerator, INSUFFICIENT_MARKER, build_prompt, is_insufficient
from pipeline import (
    run_query,
    REASON_LOW_CONFIDENCE,
    REASON_NOT_IN_DOCUMENTS,
    REASON_NO_RESULTS,
    REASON_NO_KEYWORD_MATCH,
    REASON_ERROR
)


def chunk(source, similarity, text="some text", page=1):
    return {
        "chunk_id": f"{source}::p{page}::c0",
        "text": text,
        "source": source,
        "page": page,
        "distance": 1 - similarity,
        "similarity": similarity,
    }


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve_documents(self, query, top_k=3):
        return self.results


class FakeGenerator:
    def __init__(self, answer="An answer.", error=None):
        self.answer, self.error, self.calls = answer, error, 0

    def generate_answer(self, question, context, cautious=False):
        self.calls += 1
        if self.error:
            raise self.error
        return self.answer


# The "Virat Kohli" case: documents are about neural networks, the question is not.
OFF_TOPIC = [
    chunk("nn.pdf", 0.14), chunk("nn.pdf", 0.12), chunk("nn.pdf", 0.10),
    chunk("ml.pdf", 0.11), chunk("ml.pdf", 0.09),
]

NN_TEXT = "A neural network is a model made of layers of neurons."

ON_TOPIC = [
    chunk("nn.pdf", 0.72, NN_TEXT), chunk("nn.pdf", 0.65, NN_TEXT), chunk("nn.pdf", 0.55, NN_TEXT),
    chunk("ml.pdf", 0.62, NN_TEXT), chunk("ml.pdf", 0.50, NN_TEXT),
    chunk("old.pdf", 0.12),
]


def test_off_topic_question_abstains_cleanly():
    gen = FakeGenerator()
    outcome = run_query("jersey number of virat kohli", FakeRetriever(OFF_TOPIC), gen)

    assert outcome.abstained
    assert outcome.reason == REASON_LOW_CONFIDENCE
    assert outcome.answered_documents == []
    assert gen.calls == 0                      # LLM is never called on weak evidence
    assert outcome.best_document.decision.level == "Low"


def test_on_topic_question_is_answered_and_weak_docs_dropped():
    gen = FakeGenerator("Neural networks are ...")
    outcome = run_query("what is a neural network", FakeRetriever(ON_TOPIC), gen)

    assert not outcome.abstained
    assert [d.source for d in outcome.answered_documents] == ["nn.pdf", "ml.pdf"]
    assert [d.source for d in outcome.skipped_documents] == ["old.pdf"]
    assert gen.calls == 2                      # nothing generated for old.pdf


def test_medium_confidence_is_answered_with_caution():
    results = [chunk("a.pdf", 0.55), chunk("a.pdf", 0.45), chunk("a.pdf", 0.40)]
    outcome = run_query("q", FakeRetriever(results), FakeGenerator("Partial."))

    assert outcome.answered_documents[0].decision.action == "answer_with_caution"


def test_llm_says_context_does_not_answer_means_abstain():
    # Embedding score looked fine, but the passages do not contain the answer.
    gen = FakeGenerator(INSUFFICIENT_MARKER)
    outcome = run_query("q", FakeRetriever(ON_TOPIC[:3]), gen)

    assert outcome.abstained
    assert outcome.reason == REASON_NOT_IN_DOCUMENTS
    assert outcome.answered_documents == []


def test_empty_retrieval_abstains():
    outcome = run_query("q", FakeRetriever([]), FakeGenerator())

    assert outcome.abstained and outcome.reason == REASON_NO_RESULTS
    assert outcome.best_document is None


def test_api_error_is_reported_not_called_abstention():
    outcome = run_query("q", FakeRetriever(ON_TOPIC[:3]), FakeGenerator(error=RuntimeError("down")))

    assert not outcome.abstained
    assert outcome.reason == REASON_ERROR
    assert outcome.errors[0].error == "down"


def test_thresholds_are_respected():
    results = [chunk("a.pdf", 0.30), chunk("a.pdf", 0.25), chunk("a.pdf", 0.20)]   # ~ 26%
    assert run_query("q", FakeRetriever(results), FakeGenerator()).abstained
    assert not run_query("q", FakeRetriever(results), FakeGenerator(),
                         high_threshold=50, abstain_threshold=20).abstained


def test_max_documents_limit():
    results = [chunk(f"d{i}.pdf", 0.7) for i in range(6)]
    outcome = run_query("q", FakeRetriever(results), FakeGenerator(), max_documents=2)

    assert len(outcome.documents) == 2


# ---------------- keyword safety check ----------------

# "what is house": embeddings give a medium-looking score (~50%) to a
# document about neural networks, but the word "house" never appears.
HOUSE_QUESTION_SCORES = [
    chunk("nn.pdf", 0.55, NN_TEXT), chunk("nn.pdf", 0.45, NN_TEXT), chunk("nn.pdf", 0.40, NN_TEXT)
]


def test_keyword_check_stops_high_similarity_but_unrelated_question():
    gen = FakeGenerator()
    outcome = run_query("what is house", FakeRetriever(HOUSE_QUESTION_SCORES), gen)

    assert outcome.abstained
    assert outcome.reason == REASON_NO_KEYWORD_MATCH
    assert outcome.keywords == ["house"]
    assert outcome.best_document.keywords_missing == ["house"]
    assert outcome.best_document.decision.level == "Low"
    assert gen.calls == 0


def test_keyword_check_can_be_switched_off():
    gen = FakeGenerator("Some answer.")
    outcome = run_query("what is house", FakeRetriever(HOUSE_QUESTION_SCORES), gen,
                        keyword_check=False)

    assert not outcome.abstained and gen.calls == 1


def test_keyword_check_allows_related_question_with_plurals():
    outcome = run_query("What are neural networks?", FakeRetriever(HOUSE_QUESTION_SCORES),
                        FakeGenerator("Layers of neurons."))

    assert not outcome.abstained
    assert outcome.answered_documents[0].keywords_missing == []


def test_keyword_check_needs_only_some_words_to_match():
    # 1 of 4 keywords matches (25%) -> allowed; the LLM / confidence decide the rest
    outcome = run_query("how do neural pizza ovens bake", FakeRetriever(HOUSE_QUESTION_SCORES),
                        FakeGenerator("x"))

    assert not outcome.abstained


def test_question_with_no_keywords_skips_the_check():
    outcome = run_query("what is it", FakeRetriever(HOUSE_QUESTION_SCORES), FakeGenerator("x"))

    assert outcome.keywords == [] and not outcome.abstained


def test_rewritten_query_cannot_hide_an_unrelated_question():
    class Rewriter:
        def rewrite(self, q):
            return "residential building dwelling"

    outcome = run_query("what is house", FakeRetriever(HOUSE_QUESTION_SCORES),
                        FakeGenerator("x"), rewriter=Rewriter())

    assert outcome.abstained and outcome.reason == REASON_NO_KEYWORD_MATCH
    assert "house" in outcome.keywords


def test_insufficient_marker_detection_and_prompt():
    assert is_insufficient("INSUFFICIENT_CONTEXT")
    assert is_insufficient("  insufficient context ")
    assert not is_insufficient("Neural networks are models.")
    assert not is_insufficient("")
    assert INSUFFICIENT_MARKER in build_prompt("q", "c")


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\nAll {len(tests)} tests passed.")
