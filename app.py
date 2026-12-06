import os
from pathlib import Path

import streamlit as st
from groq import Groq

import config
from decision import ANSWER_WITH_CAUTION
from embeddings import EmbeddingModel
from generator import AnswerGenerator
from indexing import build_index
from pipeline import (
    run_query,
    REASON_NO_RESULTS,
    REASON_LOW_CONFIDENCE,
    REASON_NOT_IN_DOCUMENTS,
    REASON_NO_KEYWORD_MATCH
)
from query_rewriter import QueryRewriter
from retrieval import Retriever
from vector_store import VectorStore


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Confidence-Calibrated RAG",
    page_icon="🧠",
    layout="wide"
)

config.DATA_DIR.mkdir(exist_ok=True)


# =====================================================
# 2. GROQ API CONFIGURATION
# =====================================================

def get_api_key():

    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = None

    return key or os.getenv("GROQ_API_KEY")


api_key = get_api_key()

if not api_key:
    st.error(
        "Groq API key not found. Add GROQ_API_KEY to "
        ".streamlit/secrets.toml or set it as an environment variable."
    )
    st.stop()

client = Groq(api_key=api_key)

generator = AnswerGenerator(client)
rewriter = QueryRewriter(client)


# =====================================================
# 3. INITIALIZE RAG SYSTEM
# =====================================================

@st.cache_resource
def initialize_system():

    embedding_model = EmbeddingModel()

    vector_store = VectorStore()

    return Retriever(
        vector_store=vector_store,
        embedding_model=embedding_model
    )


try:
    retriever = initialize_system()
except Exception as e:
    st.error(f"System initialization failed: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR: DOCUMENTS, INDEX AND SETTINGS
# =====================================================

with st.sidebar:

    st.header("📁 Documents")

    uploaded_files = st.file_uploader(
        "Add PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    for uploaded in uploaded_files or []:
        target = config.DATA_DIR / Path(uploaded.name).name
        target.write_bytes(uploaded.getbuffer())

    if st.button("🔄 Build / rebuild index", use_container_width=True):

        with st.spinner("Indexing PDFs..."):
            try:
                total = build_index(
                    embedding_model=retriever.embedding_model,
                    vector_store=retriever.vector_store
                )
            except Exception as e:
                total = None
                st.error(f"Indexing failed: {e}")

        if total:
            st.success(f"Indexed {total} chunks.")
        elif total == 0:
            st.warning("No readable text found in the data folder.")

    st.caption(
        f"Chunks in index: {retriever.vector_store.get_collection_count()}"
    )

    st.divider()

    st.header("⚙️ Settings")

    use_rewriter = st.checkbox("Rewrite query before retrieval", value=False)

    abstain_threshold = st.slider(
        "Abstain below (confidence %)",
        0, 100, int(config.ABSTAIN_THRESHOLD)
    )

    high_threshold = st.slider(
        "High confidence from (%)",
        0, 100, int(config.HIGH_CONFIDENCE_THRESHOLD)
    )

    # Keep thresholds consistent
    high_threshold = max(high_threshold, abstain_threshold)

    keyword_check = st.checkbox(
        "Keyword safety check",
        value=config.KEYWORD_CHECK_ENABLED,
        help="Abstain when none of the question's key words appear in "
             "the retrieved passages, even if the similarity score looks OK."
    )

    show_debug = st.checkbox(
        "Developer mode: show closest passages when abstaining",
        value=False,
        help="Only for tuning thresholds. Leave off for normal use: "
             "when the system abstains, those passages are not relevant."
    )


# =====================================================
# 5. HEADER
# =====================================================

st.title("🧠 Confidence-Calibrated RAG System")

st.markdown(
    """
    ### Evidence-Aware Multi-Document Question Answering

    Ask questions about your PDFs. The system retrieves evidence,
    calculates a confidence score for each document, and **abstains**
    when the evidence is not reliable enough to answer.
    """
)

st.divider()


# =====================================================
# 6. DISPLAY DOCUMENTS
# =====================================================

st.subheader("📚 Uploaded Documents")

pdf_files = sorted(config.DATA_DIR.glob("*.pdf"))

if pdf_files:

    cols = st.columns(3)

    for i, pdf in enumerate(pdf_files):
        with cols[i % 3]:
            st.success(f"📄 {pdf.name}")

    st.caption(f"Total documents available: {len(pdf_files)}")

else:

    st.warning(
        "No PDF files found. Add PDFs from the sidebar or place them "
        "in the data folder, then build the index."
    )

st.divider()


# =====================================================
# 7. USER QUESTION
# =====================================================

st.subheader("🔍 Ask Your Question")

# A form lets the user press Enter to submit
with st.form("question_form", border=False):

    query = st.text_input(
        "Enter your question",
        placeholder="What are the different types of neural networks?"
    )

    search_button = st.form_submit_button(
        "🚀 Generate Answers",
        type="primary",
        use_container_width=True
    )


# =====================================================
# 8. HELPERS
# =====================================================

def show_evidence(chunks, title="📖 View Retrieved Evidence"):

    with st.expander(title):

        for i, chunk in enumerate(chunks, start=1):

            st.markdown(
                f"**Chunk {i} | Page {chunk['page']} | "
                f"Similarity {chunk['similarity'] * 100:.2f}%**"
            )

            st.write(chunk["text"])

            st.divider()


def show_confidence(similarity_scores, confidence, level):

    st.markdown("### 📊 Confidence Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Best Similarity", f"{similarity_scores[0] * 100:.2f}%")
    col2.metric("Confidence Score", f"{confidence:.2f}%")
    col3.metric("Confidence Level", level)

    st.progress(min(max(confidence / 100, 0.0), 1.0))


ABSTAIN_MESSAGES = {
    REASON_NO_RESULTS: (
        "No relevant information was found in the uploaded documents."
    ),
    REASON_LOW_CONFIDENCE: (
        "Your documents do not seem to contain information about this "
        "question, so the system will not guess."
    ),
    REASON_NOT_IN_DOCUMENTS: (
        "The most similar passages were checked, but they do not actually "
        "answer this question."
    ),
    REASON_NO_KEYWORD_MATCH: (
        "The key words of your question do not appear in the retrieved "
        "passages, so they are most likely about something else."
    ),
}


def show_abstention(outcome):
    """One clean message. No evidence: it would be unrelated text."""

    st.error(
        "🚫 **The system abstains from answering.**  \n"
        + ABSTAIN_MESSAGES.get(outcome.reason, ABSTAIN_MESSAGES[REASON_LOW_CONFIDENCE])
    )

    if outcome.reason == REASON_NO_KEYWORD_MATCH and outcome.keywords:
        st.caption("Key words checked: " + ", ".join(outcome.keywords))

    best = outcome.best_document

    if best is not None:

        show_confidence(
            best.similarity_scores,
            best.confidence,
            best.decision.level
        )

        if show_debug:
            show_evidence(
                best.chunks,
                title="🛠️ Developer view: closest passages (NOT relevant evidence)"
            )

    st.info(
        "💡 Try asking about topics that are covered in your uploaded PDFs."
    )


# =====================================================
# 9. RETRIEVAL + DECISION + GENERATION
# =====================================================

if search_button:

    if not query.strip():

        st.warning("Please enter a question.")

    elif not pdf_files:

        st.warning("Please add PDF files first.")

    elif retriever.vector_store.get_collection_count() == 0:

        st.warning("The index is empty. Click 'Build / rebuild index' first.")

    else:

        try:
            with st.spinner("Searching documents and preparing answers..."):
                outcome = run_query(
                    query,
                    retriever,
                    generator,
                    rewriter=rewriter if use_rewriter else None,
                    high_threshold=high_threshold,
                    abstain_threshold=abstain_threshold,
                    keyword_check=keyword_check
                )
        except Exception as e:
            st.error(f"Retrieval error: {e}")
            st.stop()

        st.divider()
        st.subheader("📌 Generated Results")
        st.info(f"Your Question: {query}")

        if outcome.search_query != query:
            st.caption(f"Retrieval query (rewritten): {outcome.search_query}")

        # ---- nothing reliable to answer with ----
        if outcome.abstained:

            show_abstention(outcome)

        else:

            # ---- documents that produced an answer ----
            for number, doc in enumerate(outcome.answered_documents, start=1):

                st.markdown(f"## 📄 RESULT {number}")
                st.caption(f"Source Document: {doc.source}")

                st.markdown("### 🤖 Generated Answer")

                if doc.decision.action == ANSWER_WITH_CAUTION:
                    st.warning("⚠️ " + doc.decision.reason)

                st.success(doc.answer)

                show_evidence(doc.chunks)

                show_confidence(
                    doc.similarity_scores,
                    doc.confidence,
                    doc.decision.level
                )

                st.divider()

            # ---- documents that failed (API problems) ----
            for doc in outcome.errors:
                st.error(f"Groq error for {doc.source}: {doc.error}")

            # ---- summary line (no evidence for skipped documents) ----
            skipped = len(outcome.skipped_documents)
            answered = len(outcome.answered_documents)

            if answered:

                message = f"Answered from {answered} document(s)."

                if skipped:
                    message += (
                        f" {skipped} other document(s) were left out "
                        "because they are not relevant to this question."
                    )

                st.success(message)

            else:

                st.warning("No answers could be generated.")


# =====================================================
# 10. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Confidence-Calibrated RAG System | "
    "Powered by ChromaDB, Sentence Transformers and Groq"
)
