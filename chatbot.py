# Phase 3: Simple Streamlit chat UI for the medical RAG chatbot
# Run with:  streamlit run chatbot.py

import streamlit as st

# Importing this file loads the LLM, FAISS store and builds `qa_chain`.
# The `if __name__ == "__main__"` block in that file does NOT run on import.
from connect_with_llm import qa_chain

st.set_page_config(page_title="Medical Chatbot", page_icon="🩺")
st.title("🩺 Medical Chatbot")
st.caption("Answers come only from the medical PDFs in the knowledge base. "
           "This is not a substitute for professional medical advice.")

# --- Chat history ---------------------------------------------------------
# Streamlit reruns this whole script on every interaction, so the history is
# kept in st.session_state, which survives between reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar button to start over
with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def show_sources(docs):
    """Show the source chunks used for an answer inside a collapsible box."""
    with st.expander("Sources"):
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            label = f"**{i}. {source}**" + (f" (page {page + 1})" if isinstance(page, int) else "")
            st.markdown(label)
            st.caption(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))


# Re-draw all previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("docs"):
            show_sources(message["docs"])

# --- New question ---------------------------------------------------------
if prompt := st.chat_input("Ask a medical question..."):
    # Show and save the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and show the answer
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                response = qa_chain.invoke(prompt)
            answer, docs = response["answer"], response["docs"]
            st.markdown(answer)
            show_sources(docs)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "docs": docs}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
