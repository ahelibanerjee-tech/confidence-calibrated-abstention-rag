"""
Fast unit tests that need no PDFs, models or API key.

Run with:  python -m pytest test_logic.py   (or)   python test_logic.py
"""

from types import SimpleNamespace

from chunking import chunk_text
from confidence import (
    calculate_confidence,
    classify_confidence,
    distance_to_similarity
)
from decision import make_decision, ANSWER, ANSWER_WITH_CAUTION, ABSTAIN
from generator import AnswerGenerator, build_prompt
from query_rewriter import QueryRewriter


class FakeClient:
    """Mimics the Groq client."""

    def __init__(self, content=None, error=None):
        self._content = content
        self._error = error
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        if self._error:
            raise self._error
        message = SimpleNamespace(content=self._content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# ---------------- chunking ----------------

def test_chunking_overlap_and_ids():
    words = [f"w{i}" for i in range(400)]
    pages = [{"source": "a.pdf", "page": 1, "text": " ".join(words)}]

    chunks = chunk_text(pages, chunk_size=180, overlap=30)

    assert len(chunks) == 3
    assert chunks[0]["chunk_id"] == "a.pdf::p1::c0"
    assert chunks[1]["text"].split()[0] == "w150"
    assert len({c["chunk_id"] for c in chunks}) == 3


def test_chunking_rejects_bad_overlap():
    try:
        chunk_text([], chunk_size=10, overlap=10)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---------------- confidence ----------------

def test_confidence_formula():
    assert calculate_confidence([]) == 0.0
    assert calculate_confidence([0.8, 0.6, 0.4]) == round((0.6 * 0.8 + 0.4 * 0.6) * 100, 2)


def test_distance_to_similarity_is_clamped():
    assert distance_to_similarity(0.2) == 0.8
    assert distance_to_similarity(1.5) == 0.0
    assert distance_to_similarity(-0.5) == 1.0


def test_classification():
    assert classify_confidence(70, 60, 40) == "High"
    assert classify_confidence(50, 60, 40) == "Medium"
    assert classify_confidence(10, 60, 40) == "Low"


# ---------------- decision ----------------

def test_decisions():
    assert make_decision(75, 60, 40).action == ANSWER
    assert make_decision(50, 60, 40).action == ANSWER_WITH_CAUTION
    assert make_decision(20, 60, 40).action == ABSTAIN
    assert make_decision(20, 60, 40).should_answer is False


def test_decision_rejects_inverted_thresholds():
    try:
        make_decision(50, high_threshold=30, abstain_threshold=40)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---------------- generator / rewriter ----------------

def test_generator_returns_answer_and_handles_empty():
    assert AnswerGenerator(FakeClient("  Hello  ")).generate_answer("q", "c") == "Hello"
    assert "empty" in AnswerGenerator(FakeClient(None)).generate_answer("q", "c").lower()


def test_prompt_contains_question_context_and_caution():
    prompt = build_prompt("What is X?", "X is Y.", cautious=True)
    assert "What is X?" in prompt and "X is Y." in prompt
    assert "moderately relevant" in prompt


def test_rewriter_cleans_output_and_falls_back():
    assert QueryRewriter(FakeClient('"neural network types"\nextra')).rewrite("nn types?") == "neural network types"
    assert QueryRewriter(FakeClient(error=RuntimeError("boom"))).rewrite("original") == "original"
    assert QueryRewriter(FakeClient("")).rewrite("original") == "original"


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\nAll {len(tests)} tests passed.")
