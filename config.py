"""
Central configuration for the Confidence-Calibrated RAG system.

All tunable values live here so experiments (chunk size, thresholds,
models) can be changed in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_store"

# ---------------------------------------------------------------
# Models
# ---------------------------------------------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "openai/gpt-oss-20b"

# ---------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------
COLLECTION_NAME = "abstention_rag_collection"

# ---------------------------------------------------------------
# Chunking (sizes are in words)
# ---------------------------------------------------------------
CHUNK_SIZE = 180
CHUNK_OVERLAP = 30

# ---------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------
RETRIEVAL_TOP_K = 30          # chunks fetched from the whole collection
CHUNKS_PER_DOCUMENT = 3       # best chunks used per PDF
MAX_DOCUMENTS = 3             # PDFs shown per question

# ---------------------------------------------------------------
# Confidence / abstention thresholds (confidence is on a 0-100 scale)
#
#   confidence >= HIGH_CONFIDENCE_THRESHOLD  -> "High"   -> answer
#   confidence >= ABSTAIN_THRESHOLD          -> "Medium" -> answer + caution
#   confidence <  ABSTAIN_THRESHOLD          -> "Low"    -> abstain
#
# all-MiniLM-L6-v2 cosine similarities for good matches are usually
# around 0.4-0.7, so these defaults are starting points. Calibrate
# them on your own labelled questions.
# ---------------------------------------------------------------
HIGH_CONFIDENCE_THRESHOLD = 60.0
ABSTAIN_THRESHOLD = 40.0

# ---------------------------------------------------------------
# Keyword safety check (see keywords.py)
#
# Embedding similarity is never 0 for English text, so an unrelated
# question can still score ~25-30%. This check also requires that some
# of the question's important words appear in the retrieved passages.
# MIN_KEYWORD_OVERLAP = fraction of question keywords that must appear.
# ---------------------------------------------------------------
KEYWORD_CHECK_ENABLED = True
MIN_KEYWORD_OVERLAP = 0.25

# ---------------------------------------------------------------
# Generation
# ---------------------------------------------------------------
ANSWER_TEMPERATURE = 0.2
ANSWER_MAX_TOKENS = 2000      # reasoning models spend tokens thinking
REWRITE_MAX_TOKENS = 800
