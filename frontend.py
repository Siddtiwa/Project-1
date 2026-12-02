
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Document RAG Assistant")
st.caption("Upload documents and ask questions about their content.")

# --------------------------------------------------
# Document Upload
# --------------------------------------------------

st.header("1. Upload a document")

uploaded_file = st.file_uploader(
    "Choose a PDF or TXT file",
    type=["pdf", "txt"]
)

if st.button("Upload and Index", disabled=uploaded_file is None):

    with st.spinner("Uploading and processing document..."):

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
                st.write("Chunks created:", result["total_chunks"])
                st.write("Document ID:", result["document_id"])

            else:
                st.error(response.text)

        except requests.RequestException as e:
            st.error(f"Could not connect to API: {e}")


st.divider()

# --------------------------------------------------
# Question Answering
# --------------------------------------------------

st.header("2. Ask a question")

question = st.text_area(
    "Enter your question",
    placeholder="What are the requirements for information security risk assessment?"
)

top_k = st.slider(
    "Number of retrieved chunks",
    min_value=1,
    max_value=20,
    value=5
)

if st.button("Ask", disabled=not question.strip()):

    with st.spinner("Searching documents and generating answer..."):

        try:
            response = requests.post(
                f"{API_URL}/query",
                json={
                    "question": question,
                    "top_k": top_k
                },
                timeout=180
            )

            if response.status_code == 200:

                result = response.json()

                st.subheader("Answer")
                st.markdown(result["answer"])

                st.subheader("Retrieved Sources")

                for index, source in enumerate(result["sources"], 1):

                    with st.expander(f"Source {index}"):

                        st.write(
                            "Filename:",
                            source["filename"]
                        )

                        st.write(
                            "Chunk index:",
                            source["chunk_index"]
                        )

                        st.write(
                            "Distance:",
                            source["distance"]
                        )

            else:
                st.error(response.text)

        except requests.RequestException as e:
            st.error(f"Could not connect to API: {e}")
