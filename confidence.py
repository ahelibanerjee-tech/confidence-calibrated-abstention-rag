from config import HIGH_CONFIDENCE_THRESHOLD, ABSTAIN_THRESHOLD


def distance_to_similarity(distance):
    """
    Convert a ChromaDB cosine distance into a similarity in [0, 1].
    (Cosine distance = 1 - cosine similarity.)
    """

    return max(0.0, min(1.0, 1.0 - distance))


def calculate_confidence(similarity_scores):
    """
    Confidence (0-100) from similarity scores sorted best first.

    confidence = 0.6 * best similarity + 0.4 * mean similarity
    """

    if not similarity_scores:
        return 0.0

    top_score = similarity_scores[0]

    mean_score = sum(similarity_scores) / len(similarity_scores)

    confidence = (0.6 * top_score) + (0.4 * mean_score)

    return round(confidence * 100, 2)


def classify_confidence(
    confidence,
    high_threshold=HIGH_CONFIDENCE_THRESHOLD,
    abstain_threshold=ABSTAIN_THRESHOLD
):
    """Map a confidence score to High / Medium / Low."""

    if confidence >= high_threshold:
        return "High"

    if confidence >= abstain_threshold:
        return "Medium"

    return "Low"
