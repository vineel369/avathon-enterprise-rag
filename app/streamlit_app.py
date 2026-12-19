"""Streamlit interface for the frozen technical support answer flow."""

import streamlit as st

from app.answer_flow import Answer, MAX_QUESTION_CHARS, build_answer_flow


st.set_page_config(page_title="Enterprise Technical Knowledge Assistant")
st.title("Enterprise Technical Knowledge Assistant")
st.caption("Ask a standalone technical support question. Answers cite the retrieved documents.")


@st.cache_resource
def answer_flow():
    return build_answer_flow()


def render_turn(question, answer):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        if answer.fallback_reason and answer.generation_model:
            st.caption("Answered using the Groq fallback." if answer.status == "answered" else "Groq fallback used.")
        if answer.status == "service_error":
            st.error(answer.text)
        elif answer.status == "abstained":
            st.info(answer.text)
        else:
            for claim in answer.text.split("\n\n"):
                st.text(claim)
            with st.expander("Sources"):
                for citation in answer.citations:
                    st.text(f"[{citation.number}] {citation.title}\n{citation.filename}")
                    st.text(citation.quote)


turns = st.session_state.setdefault("turns", [])
for question, answer in turns:
    render_turn(question, answer)

if question := st.chat_input("Ask a technical support question", max_chars=MAX_QUESTION_CHARS):
    if question.strip():
        with st.spinner("Searching documents and checking evidence…"):
            try:
                answer = answer_flow().answer(question)
            except Exception:
                answer = Answer(
                    "service_error",
                    "The answer service is unavailable. Check the Qdrant index and LiteLLM configuration.",
                )
        turns.append((question, answer))
        render_turn(question, answer)
