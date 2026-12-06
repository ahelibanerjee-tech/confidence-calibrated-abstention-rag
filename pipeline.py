"""
Question -> retrieval -> per-document confidence -> decision -> answer.

This module holds the whole query flow WITHOUT any Streamlit code, so it
can be unit-tested. The UI (app.py) only displays what it returns.

Key rule: a document that abstains (or whose passages do not actually
answer the question) is dropped from the results. Its passages are never
shown as "evidence" because they would only be unrelated text.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import config
from confidence import calculate_confidence
from decision import Decision, make_decision, ABSTAIN, ANSWER_WITH_CAUTION
from generator import is_insufficient
from keywords import extract_keywords, keyword_overlap, passes_keyword_check

# Why the system did not answer
REASON_NO_RESULTS = "no_results"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_NOT_IN_DOCUMENTS = "not_in_documents"
REASON_NO_KEYWORD_MATCH = "no_keyword_match"
REASON_ERROR = "error"


@dataclass
class DocumentResult:
    source: str
    chunks: list
    similarity_scores: List[float]
    confidence: float
    decision: Decision
    answer: Optional[str] = None
    not_in_context: bool = False      # LLM said the passages do not answer it
    keyword_check_failed: bool = False
    keywords_matched: list = field(default_factory=list)
    keywords_missing: list = field(default_factory=list)
    error: Optional[str] = None

    @property
    def answered(self):
        return self.answer is not None and not self.not_in_context


@dataclass
class QueryOutcome:
    query: str
    search_query: str
    documents: List[DocumentResult] = field(default_factory=list)
    keywords: list = field(default_factory=list)

    @property
    def answered_documents(self):
        return [d for d in self.documents if d.answered]

    @property
    def skipped_documents(self):
        return [d for d in self.documents if not d.answered and not d.error]

    @property
    def errors(self):
        return [d for d in self.documents if d.error]

    @property
    def best_document(self):
        """The document with the highest confidence (or None)."""
        if not self.documents:
            return None
        return max(self.documents, key=lambda d: d.confidence)

    @property
    def abstained(self):
        return not self.answered_documents and not self.errors

    @property
    def reason(self):
        if self.answered_documents:
            return None
        if not self.documents:
            return REASON_NO_RESULTS
        if self.errors:
            return REASON_ERROR
        if any(d.not_in_context for d in self.documents):
            return REASON_NOT_IN_DOCUMENTS
        if any(d.keyword_check_failed for d in self.documents):
            return REASON_NO_KEYWORD_MATCH
        return REASON_LOW_CONFIDENCE


def group_by_source(results):
    """Group retrieved chunks by PDF."""

    grouped = {}

    for result in results:
        grouped.setdefault(result["source"], []).append(result)

    return grouped


def rank_documents(results, chunks_per_document=config.CHUNKS_PER_DOCUMENT):
    """
    Score every document that appears in the results.

    Returns a list of (source, selected_chunks, similarity_scores,
    confidence) sorted by confidence, best document first.
    """

    ranked = []

    for source, chunks in group_by_source(results).items():

        selected = sorted(chunks, key=lambda c: c["distance"])[:chunks_per_document]
        similarities = [c["similarity"] for c in selected]

        ranked.append((
            source,
            selected,
            similarities,
            calculate_confidence(similarities)
        ))

    ranked.sort(key=lambda item: item[3], reverse=True)

    return ranked


def run_query(
    query,
    retriever,
    generator,
    rewriter=None,
    high_threshold=config.HIGH_CONFIDENCE_THRESHOLD,
    abstain_threshold=config.ABSTAIN_THRESHOLD,
    top_k=config.RETRIEVAL_TOP_K,
    max_documents=config.MAX_DOCUMENTS,
    chunks_per_document=config.CHUNKS_PER_DOCUMENT,
    keyword_check=config.KEYWORD_CHECK_ENABLED,
    min_keyword_overlap=config.MIN_KEYWORD_OVERLAP
):
    """Run the full pipeline for one question and return a QueryOutcome."""

    search_query = rewriter.rewrite(query) if rewriter else query

    outcome = QueryOutcome(query=query, search_query=search_query)

    # Keywords come from the original question (and the rewritten one,
    # if different) so rewriting can never hide an unrelated question.
    keywords = extract_keywords(query)

    for word in extract_keywords(search_query):
        if word not in keywords:
            keywords.append(word)

    outcome.keywords = keywords

    results = retriever.retrieve_documents(search_query, top_k=top_k)

    if not results:
        return outcome

    ranked = rank_documents(results, chunks_per_document)[:max_documents]

    for source, chunks, similarities, confidence in ranked:

        decision = make_decision(
            confidence,
            high_threshold=high_threshold,
            abstain_threshold=abstain_threshold
        )

        doc = DocumentResult(
            source=source,
            chunks=chunks,
            similarity_scores=similarities,
            confidence=confidence,
            decision=decision
        )

        outcome.documents.append(doc)

        # Second opinion: do the question's words appear in the passages?
        if keyword_check and keywords:

            matched, missing, ratio = keyword_overlap(
                keywords, [c["text"] for c in chunks]
            )

            doc.keywords_matched = matched
            doc.keywords_missing = missing

            if decision.action != ABSTAIN and not passes_keyword_check(
                ratio, min_keyword_overlap
            ):
                doc.keyword_check_failed = True
                doc.decision = Decision(
                    ABSTAIN, confidence, "Low",
                    "None of the question's key words appear in the "
                    "retrieved passages."
                )

        if doc.decision.action == ABSTAIN:
            continue                     # never call the LLM on weak evidence

        context = "\n\n".join(c["text"] for c in chunks)

        try:
            answer = generator.generate_answer(
                query,
                context,
                cautious=(decision.action == ANSWER_WITH_CAUTION)
            )
        except Exception as e:
            doc.error = str(e)
            continue

        if is_insufficient(answer):
            doc.not_in_context = True
        else:
            doc.answer = answer

    return outcome
