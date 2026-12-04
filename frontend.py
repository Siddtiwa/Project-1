import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Document RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Document RAG Chatbot")
st.caption("Upload a document and have a conversation with it.")


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Sidebar: Document Upload and Settings
# --------------------------------------------------

with st.sidebar:

    st.header("Document")

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"]
    )

    if st.button(
        "Upload and Index",
        disabled=uploaded_file is None,
        use_container_width=True
    ):

        with st.spinner("Processing document..."):

            try:
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },
                    timeout=300
                )

                if response.status_code == 200:

                    result = response.json()

                    st.success("Document indexed successfully!")

                    st.write("Filename:", result["filename"])
                    st.write("Chunks:", result["total_chunks"])
                    st.write("Document ID:", result["document_id"])

                    # Clear previous conversation for the new upload.
                    st.session_state.messages = []

                else:
                    st.error(response.text)

            except requests.RequestException as e:
                st.error(f"Could not connect to API: {e}")

    st.divider()

    st.header("Settings")

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# Display Previous Messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander(
                    f"Retrieved Sources ({len(sources)})"
                ):

                    for index, source in enumerate(sources, 1):

                        st.markdown(f"**Source {index}**")

                        st.write(
                            "Filename:",
                            source["filename"]
                        )

                        st.write(
                            "Chunk index:",
                            source["chunk_index"]
                        )

                        st.write(
                            "Dense distance:",
                            source["dense_distance"]
                        )

                        st.write(
                            "RRF score:",
                            source["rrf_score"]
                        )

                        st.write(
                            "Reranker score:",
                            source["reranker_score"]
                        )


# --------------------------------------------------
# Chat Input
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your document..."
)


if question:

    # Capture previous conversation before adding the new question.
    chat_history = [
        {
            "role": message["role"],
            "content": message["content"]
        }
        for message in st.session_state.messages
    ]

    with st.spinner("Thinking..."):

        try:

            response = requests.post(
                f"{API_URL}/query",
                json={
                    "question": question,
                    "top_k": top_k,
                    "chat_history": chat_history
                },
                timeout=180
            )

            if response.status_code == 200:

                result = response.json()

                # Store the successful exchange.
                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })

                # Refresh to display the new messages.
                st.rerun()

            else:
                st.error(
                    f"API Error ({response.status_code}): "
                    f"{response.text}"
                )

        except requests.RequestException as e:

            st.error(f"Could not connect to API: {e}")
