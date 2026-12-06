"""Tests for keywords.py.  Run with: python -m pytest test_keywords.py"""

from keywords import extract_keywords, keyword_overlap, passes_keyword_check


def test_extract_keywords_drops_stopwords_and_duplicates():
    assert extract_keywords("What is a house?") == ["house"]
    assert extract_keywords("What's the jersey number of Virat Kohli") == [
        "jersey", "number", "virat", "kohli"
    ]
    assert extract_keywords("house House HOUSE") == ["house"]


def test_acronyms_are_kept_but_short_words_are_not():
    assert extract_keywords("What is AI?") == ["ai"]
    assert extract_keywords("what is an ox") == []
    assert extract_keywords("Explain CNN and RNN") == ["cnn", "rnn"]


def test_non_english_or_empty_text_gives_no_keywords():
    assert extract_keywords("") == []
    assert extract_keywords(None) == []
    assert extract_keywords("ঘর কি") == []


def test_overlap_handles_plurals_and_endings():
    matched, missing, ratio = keyword_overlap(
        ["networks", "learning", "house"],
        ["A neural network is trained by learned weights."]
    )
    assert matched == ["networks", "learning"]
    assert missing == ["house"]
    assert round(ratio, 2) == 0.67


def test_overlap_without_keywords_never_blocks():
    assert keyword_overlap([], ["anything"]) == ([], [], 1.0)
    assert passes_keyword_check(1.0)


def test_no_false_match_on_words_that_merely_start_the_same():
    assert keyword_overlap(["cat"], ["category theory"])[1] == ["cat"]
    assert keyword_overlap(["house"], ["household budget"])[1] == ["house"]


def test_common_word_variants_match():
    for keyword, text in [
        ("house", "Many houses were built"), ("houses", "a house"),
        ("types", "one type of model"), ("images", "an image"),
        ("running", "they run daily"), ("making", "to make things"),
        ("networks", "a network"),
    ]:
        assert keyword_overlap([keyword], [text])[2] == 1.0, (keyword, text)


def test_threshold():
    assert passes_keyword_check(0.25) and not passes_keyword_check(0.2)


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"\nAll {len(tests)} tests passed.")
