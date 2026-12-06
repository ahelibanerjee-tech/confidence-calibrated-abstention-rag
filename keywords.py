"""
Keyword safety check.

Embedding similarity alone is never exactly 0 for English text, so a
question like "what is house" can still get ~25-30% confidence against
a document about neural networks. This module adds a second, independent
signal: do the question's important words appear in the retrieved text?

If none (or too few) of them do, the evidence is treated as unrelated.
"""

import re

from config import MIN_KEYWORD_OVERLAP

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that",
    "this", "these", "those", "there", "here", "what", "whats", "which",
    "who", "whom", "whose", "when", "where", "why", "how", "is", "are",
    "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "doing", "done", "have", "has", "had", "having", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "of",
    "in", "on", "at", "to", "for", "from", "by", "with", "about", "into",
    "over", "under", "between", "through", "as", "it", "its", "i", "me",
    "my", "we", "our", "you", "your", "he", "she", "they", "them", "his",
    "her", "their", "tell", "give", "explain", "describe", "define",
    "please", "mean", "means", "meaning", "difference", "different",
    "some", "any", "all", "each", "many", "much", "more", "most", "very",
    "also", "not", "no", "yes", "so", "such", "own", "same", "use", "used",
    "using", "get", "make", "made", "like", "know", "say", "said",
}

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _forms(word):
    """
    Spelling variants of a word, so "networks"/"network", "houses"/"house"
    and "learning"/"learn" all share at least one form.
    """

    word = word.lower()
    forms = {word}

    for suffix in ("ing", "ed", "es", "ly", "s"):

        if word.endswith(suffix) and len(word) - len(suffix) >= 3:

            base = word[:-len(suffix)]
            forms.add(base)
            forms.add(base + "e")                      # making -> make

            if len(base) > 3 and base[-1] == base[-2]:
                forms.add(base[:-1])                   # running -> run

    for form in list(forms):
        if form.endswith("e") and len(form) > 3:
            forms.add(form[:-1])                       # house -> hous

    return forms


def extract_keywords(text):
    """
    Important words of a question, lower-cased and without duplicates.
    Short words are ignored unless they are acronyms like "AI" or "NLP".
    """

    keywords = []

    for token in _TOKEN.findall(text or ""):

        lower = token.lower()

        if lower in STOPWORDS:
            continue

        if len(token) < 3 and not (len(token) == 2 and token.isupper()):
            continue

        if lower not in keywords:
            keywords.append(lower)

    return keywords


def keyword_overlap(keywords, texts):
    """
    Check which keywords occur in the given texts.

    Returns (matched, missing, ratio). With no keywords the check cannot
    say anything, so ratio is 1.0 (the caller should not abstain).
    """

    if not keywords:
        return [], [], 1.0

    text_forms = set()

    for text in texts:
        for token in _TOKEN.findall(text.lower()):
            text_forms |= _forms(token)

    matched = [k for k in keywords if _forms(k) & text_forms]
    missing = [k for k in keywords if k not in matched]

    return matched, missing, len(matched) / len(keywords)


def passes_keyword_check(ratio, minimum=MIN_KEYWORD_OVERLAP):
    return ratio >= minimum
