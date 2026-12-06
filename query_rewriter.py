from config import GROQ_MODEL_NAME, REWRITE_MAX_TOKENS

MAX_REWRITE_CHARS = 300

REWRITE_PROMPT = (
    "Rewrite the user's question as a clear, self-contained search "
    "query for retrieving passages from technical documents. Keep the "
    "original meaning, expand abbreviations if helpful, and do not "
    "answer the question. Reply with the rewritten query only, on a "
    "single line.\n\nQuestion: {question}\n\nRewritten query:"
)


class QueryRewriter:
    """Optional LLM step that rewrites a question for better retrieval."""

    def __init__(self, client, model_name=GROQ_MODEL_NAME):

        self.client = client
        self.model_name = model_name

    def rewrite(self, query):
        """Return a rewritten query, or the original if anything fails."""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{
                    "role": "user",
                    "content": REWRITE_PROMPT.format(question=query)
                }],
                temperature=0.0,
                max_completion_tokens=REWRITE_MAX_TOKENS
            )

            text = response.choices[0].message.content or ""

        except Exception:
            return query

        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]

        if not lines:
            return query

        rewritten = lines[0].strip("\"' ")

        if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
            return query

        return rewritten
