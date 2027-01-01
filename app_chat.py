import uuid

import streamlit as st

from rag import RagService


# Page title
st.title("AI Customer Support")

# Divider
st.divider()

# Store chat history in session state
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hello! How can I help you today?"
        }
    ]

# Give each browser session its own history, so users do not see each other's chats
if "session_id" not in st.session_state:
    st.session_state["session_id"] = uuid.uuid4().hex

# Store RAG service instance in session state
if "rag_service" not in st.session_state:
    st.session_state["rag_service"] = RagService()


def show_sources(sources):
    if sources:
        st.caption("Retrieved from: " + ", ".join(sources))


# Display chat history
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        show_sources(message.get("sources"))

# User input box
user_prompt = st.chat_input()

if user_prompt:
    # Display user message
    st.chat_message("user").write(user_prompt)
    st.session_state["messages"].append(
        {"role": "user", "content": user_prompt}
    )

    sources = []

    def answer_stream():
        """Yield the answer as it arrives and collect the source file names."""
        session_config = {"configurable": {"session_id": st.session_state["session_id"]}}
        for chunk in st.session_state["rag_service"].chain.stream({"input": user_prompt}, session_config):
            for doc in chunk.get("docs", []):
                source = doc.metadata.get("source", "unknown file")
                if source not in sources:
                    sources.append(source)
            if "answer" in chunk:
                yield chunk["answer"]

    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            answer = st.write_stream(answer_stream())
        show_sources(sources)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
