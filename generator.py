from config import (
    GROQ_MODEL_NAME,
    ANSWER_TEMPERATURE,
    ANSWER_MAX_TOKENS
)

SYSTEM_PROMPT = (
    "You are a document-grounded question answering assistant."
)

# The model must reply with exactly this marker when the retrieved context
# does not contain anything that answers the question. The app then treats
# the document as "not relevant" instead of showing a made-up answer.
INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"

CAUTION_NOTE = (
    "The retrieved evidence is only moderately relevant, so be "
    "especially careful: state clearly which parts of the question "
    "the context does not cover."
)


def build_prompt(question, context, cautious=False):
    """Build the user prompt sent to the LLM."""

    lines = [
        "Answer the user's question using ONLY the information "
        "provided in the retrieved context.",
        "",
        "Instructions:",
        "1. Do not use outside knowledge.",
        "2. Do not invent information.",
        "3. Give a clear and understandable answer.",
        "4. If the context contains NOTHING that answers the question "
        "(for example the question is about a different topic), reply "
        f"with exactly {INSUFFICIENT_MARKER} and nothing else.",
        "5. If the context answers only part of the question, answer that "
        "part and clearly say what is missing.",
        "6. Keep the answer relevant to the question.",
    ]

    if cautious:
        lines.append("7. " + CAUTION_NOTE)

    lines += [
        "",
        "USER QUESTION:",
        question,
        "",
        "RETRIEVED CONTEXT:",
        context,
        "",
        "ANSWER:",
    ]

    return "\n".join(lines)


def is_insufficient(answer):
    """True if the model said the context cannot answer the question."""

    return bool(answer) and INSUFFICIENT_MARKER in answer.upper().replace(" ", "_")


class AnswerGenerator:
    """Generates grounded answers with a Groq chat model."""

    def __init__(self, client, model_name=GROQ_MODEL_NAME):

        self.client = client
        self.model_name = model_name

    def generate_answer(self, question, context, cautious=False):

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, context, cautious)}
            ],
            temperature=ANSWER_TEMPERATURE,
            max_completion_tokens=ANSWER_MAX_TOKENS
        )

        answer = response.choices[0].message.content

        if not answer or not answer.strip():
            return "The model returned an empty answer. Please try again."

        return answer.strip()
