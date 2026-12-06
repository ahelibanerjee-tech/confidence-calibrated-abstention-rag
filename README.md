# Confidence-Calibrated RAG with Abstention

A multi-document RAG system that scores how reliable the retrieved
evidence is and **abstains** instead of answering when confidence is low.

## Pipeline

PDFs -> `ingestion.py` -> `chunking.py` -> `embeddings.py` -> `vector_store.py` (ChromaDB)
Question -> (optional `query_rewriter.py`) -> `retrieval.py` -> `confidence.py` -> `decision.py`
-> answer (`generator.py`), answer with caution, or abstain.

The whole question flow lives in `pipeline.py` (no Streamlit code), and
`app.py` only displays its result.

| File | Purpose |
|---|---|
| `config.py` | All settings: paths, models, chunk size, thresholds |
| `indexing.py` | Builds the vector index from `data/*.pdf` |
| `confidence.py` | Confidence score (0.6 x best + 0.4 x mean similarity) |
| `decision.py` | Answer / answer-with-caution / abstain |
| `keywords.py` | Keyword safety check: do the question's words appear in the passages? |
| `pipeline.py` | Question -> retrieval -> confidence -> decision -> answer (testable) |
| `app.py` | Streamlit UI |
| `test_logic.py`, `test_pipeline.py`, `test_keywords.py` | Unit tests (no PDFs, models or API key needed) |

## Setup

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # add your Groq key
```

Put PDFs in `data/` (or upload them in the app sidebar), then:

```bash
python indexing.py          # build the index (or use the sidebar button)
streamlit run app.py
python -m pytest test_logic.py test_pipeline.py test_keywords.py
```

## Tuning

Thresholds in `config.py` (`HIGH_CONFIDENCE_THRESHOLD`, `ABSTAIN_THRESHOLD`)
are starting values. Calibrate them on labelled answerable and
unanswerable questions; the sidebar sliders let you experiment live.

## Behaviour when the question is not in your documents

* Confidence below the abstain threshold -> **one** clear abstain message
  with the confidence score. No answer, no evidence passages (they would
  only be unrelated text), and the LLM is not called at all.
* Keyword safety check: embedding similarity is never 0 for English text,
  so an unrelated question (e.g. "what is house") can still score ~25-30%
  or more. If fewer than `MIN_KEYWORD_OVERLAP` (25%) of the question's
  important words appear in the retrieved passages, the system abstains
  even when the score looks fine. Switch it off in the sidebar or set
  `KEYWORD_CHECK_ENABLED = False` in `config.py`. Limitation: a question
  that uses a synonym ("car" vs "automobile") can be abstained wrongly.
* Confidence looks fine but the LLM finds nothing that answers the
  question (it replies `INSUFFICIENT_CONTEXT`) -> treated the same way.
* Several PDFs: documents that are not relevant are simply left out;
  evidence is shown only under answers that were actually generated.
* Sidebar -> *Developer mode* (off by default) shows the closest passages
  even when abstaining, only to help you tune the thresholds.
