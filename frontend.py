import os
import requests
import streamlit as st


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="DocuMind | Knowledge Assistant",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Professional application styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172033;
        --muted: #667085;
        --line: #E7EAF0;
        --surface: #FFFFFF;
        --canvas: #F6F8FB;
        --brand: #3157D5;
        --brand-dark: #2445B5;
        --brand-soft: #EEF2FF;
        --success-soft: #ECFDF3;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background: var(--canvas);
    }

    [data-testid="stHeader"] {
        background: rgba(246, 248, 251, 0.88);
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.35rem;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.1rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.035em;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 0 0 1.7rem 0.15rem;
    }

    .brand-mark {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 21px;
        font-weight: 800;
        background: linear-gradient(145deg, #4569E8, #2746B8);
        box-shadow: 0 5px 14px rgba(49, 87, 213, 0.22);
    }

    .brand-name {
        font-family: 'Manrope', sans-serif;
        font-size: 17px;
        line-height: 1.2;
        font-weight: 800;
        color: #172033;
    }

    .brand-caption {
        margin-top: 3px;
        font-size: 11px;
        color: #8490A3;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        font-weight: 700;
    }

    .page-eyebrow {
        color: var(--brand);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .page-title {
        font-family: 'Manrope', sans-serif;
        font-size: clamp(29px, 3.4vw, 39px);
        font-weight: 800;
        letter-spacing: -0.055em;
        color: #172033;
        line-height: 1.15;
        margin: 0;
    }

    .page-subtitle {
        color: #697586;
        font-size: 15px;
        margin-top: 9px;
        margin-bottom: 0;
    }

    .top-rule {
        height: 1px;
        background: var(--line);
        margin: 1.5rem 0 1.35rem 0;
    }

    .section-label {
        color: #344054;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        margin: 0.35rem 0 0.7rem 0;
    }

    .sidebar-note {
        background: #F7F8FC;
        border: 1px solid #EAECF2;
        border-radius: 12px;
        padding: 12px 13px;
        color: #667085;
        font-size: 12px;
        line-height: 1.55;
        margin-top: 10px;
    }

    .document-card {
        background: #F8FAFF;
        border: 1px solid #E4EAFE;
        border-radius: 13px;
        padding: 13px 14px;
        margin: 12px 0 8px 0;
    }

    .document-card-title {
        color: #243B83;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .document-card-detail {
        color: #667085;
        font-size: 12px;
        line-height: 1.5;
        overflow-wrap: anywhere;
    }

    .welcome-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 27px 28px;
        margin: 1.2rem 0 1.2rem 0;
        box-shadow: 0 3px 12px rgba(16, 24, 40, 0.025);
    }

    .welcome-icon {
        width: 43px;
        height: 43px;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: var(--brand-soft);
        color: var(--brand);
        font-size: 22px;
        margin-bottom: 15px;
    }

    .welcome-heading {
        font-family: 'Manrope', sans-serif;
        color: #172033;
        font-weight: 800;
        font-size: 20px;
        letter-spacing: -0.035em;
        margin-bottom: 7px;
    }

    .welcome-copy {
        color: #667085;
        font-size: 14px;
        line-height: 1.65;
        max-width: 680px;
    }

    .suggestion {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 11px;
        padding: 12px 14px;
        color: #475467;
        font-size: 13px;
        min-height: 48px;
    }

    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 15px 17px;
        margin-bottom: 13px;
        box-shadow: 0 2px 8px rgba(16, 24, 40, 0.025);
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #F0F4FF;
        border-color: #E1E8FF;
    }

    [data-testid="stChatMessageContent"] {
        color: #253047;
        font-size: 14px;
        line-height: 1.7;
    }

    [data-testid="stChatInput"] {
        border-color: #D9DFEA !important;
        border-radius: 15px !important;
        background: #FFFFFF !important;
        box-shadow: 0 5px 18px rgba(16, 24, 40, 0.055);
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #8EA5F5 !important;
        box-shadow: 0 0 0 3px rgba(49, 87, 213, 0.10);
    }

    .stButton > button {
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
        font-size: 13px;
        transition: all 0.15s ease;
    }

    .stButton > button[kind="primary"] {
        background: var(--brand);
        border: 1px solid var(--brand);
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        background: var(--brand-dark);
        border-color: var(--brand-dark);
    }

    .stButton > button[kind="secondary"] {
        background: white;
        border: 1px solid #D9DFEA;
        color: #344054;
    }

    .stButton > button[kind="secondary"]:hover {
        border-color: #AAB8E8;
        color: var(--brand);
        background: #FAFBFF;
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed #C8D1E2;
        border-radius: 13px;
        background: #FAFBFD;
        padding: 8px;
    }

    [data-testid="stSlider"] [data-baseweb="slider"] {
        margin-top: 4px;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    .source-heading {
        color: #344054;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .source-meta {
        color: #667085;
        font-size: 12px;
        line-height: 1.7;
        overflow-wrap: anywhere;
    }

    .footer-note {
        color: #98A2B3;
        font-size: 11px;
        text-align: center;
        padding: 18px 0 4px 0;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.25rem;
        }
        .welcome-card {
            padding: 21px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_info" not in st.session_state:
    st.session_state.document_info = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None

if "confirm_clear_vector_db" not in st.session_state:
    st.session_state.confirm_clear_vector_db = False


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def format_value(value):
    """Return a readable value for optional source metadata."""
    if value is None:
        return "Not provided"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_sources(sources):
    """Render retrieved source metadata without assuming every key exists."""
    if not sources:
        return

    with st.expander(f"Retrieved sources · {len(sources)}", expanded=False):
        for index, source in enumerate(sources, start=1):
            st.markdown(
                f'<div class="source-heading">Source {index}</div>',
                unsafe_allow_html=True,
            )

            filename = source.get("filename", "Unknown file")
            chunk_index = source.get("chunk_index", "—")

            st.markdown(
                f"""
                <div class="source-meta">
                    <strong>File:</strong> {filename}<br>
                    <strong>Chunk:</strong> {chunk_index}<br>
                    <strong>Dense distance:</strong> {format_value(source.get("dense_distance"))}<br>
                    <strong>RRF score:</strong> {format_value(source.get("rrf_score"))}<br>
                    <strong>Reranker score:</strong> {format_value(source.get("reranker_score"))}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if index < len(sources):
                st.divider()


def upload_document(uploaded_file):
    """Send a document to the existing FastAPI upload endpoint."""
    try:
        response = requests.post(
            f"{API_URL}/documents/upload",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            },
            timeout=300,
        )

        if response.status_code != 200:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            st.error(f"Upload failed ({response.status_code}): {detail}")
            return

        result = response.json()

        st.session_state.document_info = {
            "filename": result.get("filename", uploaded_file.name),
            "total_chunks": result.get("total_chunks"),
            "document_id": result.get("document_id"),
        }

        # A new document starts a fresh conversation.
        st.session_state.messages = []
        st.session_state.last_error = None
        st.success("Your document has been indexed and is ready to query.")

    except requests.RequestException as exc:
        st.error(f"Could not connect to the API at {API_URL}. Details: {exc}")
    except ValueError:
        st.error("The API returned a response that was not valid JSON.")


def clear_vector_database():
    try:
        response = requests.delete(f"{API_URL}/documents/clear", timeout=120)
        if response.status_code != 200:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            st.error(f"Could not clear vector database ({response.status_code}): {detail}")
            return

        result = response.json()
        deleted = result.get("deleted_chunks", 0)
        st.session_state.messages = []
        st.session_state.document_info = None
        st.session_state.confirm_clear_vector_db = False
        st.success(f"Vector database cleared. {deleted} indexed chunks deleted.")
        st.rerun()
    except requests.RequestException as exc:
        st.error(f"Could not connect to the API at {API_URL}. Details: {exc}")
    except ValueError:
        st.error("The API returned a response that was not valid JSON.")


def submit_question(question, top_k):
    """Send the question and existing conversation to the query endpoint."""
    chat_history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages
        if message["role"] in ("user", "assistant")
    ]

    try:
        response = requests.post(
            f"{API_URL}/query",
            json={
                "question": question,
                "top_k": top_k,
                "chat_history": chat_history,
            },
            timeout=180,
        )

        if response.status_code != 200:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            st.error(f"Request failed ({response.status_code}): {detail}")
            return

        result = response.json()
        answer = result.get("answer")
        if not answer:
            st.error("The API response did not contain an answer.")
            return

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": result.get("sources", []),
            }
        )
        st.session_state.last_error = None
        st.rerun()

    except requests.RequestException as exc:
        st.error(f"Could not connect to the API at {API_URL}. Details: {exc}")
    except ValueError:
        st.error("The API returned a response that was not valid JSON.")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">◈</div>
            <div>
                <div class="brand-name">DocuMind</div>
                <div class="brand-caption">Document intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Knowledge source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Add a document",
        type=["pdf", "txt"],
        help="Supported formats: PDF and TXT.",
        label_visibility="collapsed",
    )

    if st.button(
        "Upload and index document",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    ):
        with st.spinner("Parsing document and building the index..."):
            upload_document(uploaded_file)

    document_info = st.session_state.document_info
    if document_info:
        chunks = document_info.get("total_chunks")
        chunks_label = f"{chunks} passages indexed" if chunks is not None else "Index created"

        st.markdown(
            f"""
            <div class="document-card">
                <div class="document-card-title">ACTIVE DOCUMENT</div>
                <div class="document-card-detail">
                    {document_info["filename"]}<br>
                    {chunks_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sidebar-note">
                Upload a PDF or TXT file to create a searchable knowledge source.
                Your questions will be answered using the indexed document.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Retrieval settings</div>', unsafe_allow_html=True)

    top_k = st.slider(
        "Candidate passages",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of passages requested by the query API.",
    )

    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Data management</div>', unsafe_allow_html=True)

    if not st.session_state.confirm_clear_vector_db:
        if st.button(
            "Clear vector database",
            use_container_width=True,
            type="secondary",
            help="Permanently deletes all indexed chunks from ChromaDB.",
        ):
            st.session_state.confirm_clear_vector_db = True
            st.rerun()
    else:
        st.warning(
            "This permanently deletes all indexed chunks in ChromaDB. "
            "Uploaded source files on disk will not be deleted."
        )
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Yes, clear it", type="primary", use_container_width=True):
                with st.spinner("Clearing indexed data..."):
                    clear_vector_database()
        with cancel_col:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_clear_vector_db = False
                st.rerun()

    st.markdown(
        """
        <div class="sidebar-note">
            <strong>Workspace</strong><br>
            Responses are generated from retrieved document passages.
            Review the source details below each answer when validating a response.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="footer-note">DOCUMIND · DOCUMENT Q&A</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# Main workspace header
# --------------------------------------------------

st.markdown('<div class="page-eyebrow">DOCUMENT WORKSPACE</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Ask your documents.</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-subtitle">A focused workspace for exploring information in your uploaded files.</p>',
    unsafe_allow_html=True,
)
st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)


# --------------------------------------------------
# Conversation area
# --------------------------------------------------

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-icon">✦</div>
            <div class="welcome-heading">Your document assistant is ready.</div>
            <div class="welcome-copy">
                Upload a document from the sidebar, then ask a question in the message
                box below. The assistant will search the indexed content and return an
                answer with the retrieved source details.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.document_info:
        st.info("Start by uploading a PDF or TXT document from the left sidebar.")
    else:
        st.caption("Try asking a question about the document's key topics, requirements, or definitions.")

for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "assistant"

    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

# --------------------------------------------------
# Chat input
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your document...",
    disabled=st.session_state.document_info is None,
)

if question:
    with st.spinner("Searching the document and preparing an answer..."):
        submit_question(question, top_k)


st.markdown(
    '<div class="footer-note">Check retrieved sources when accuracy matters. Generated answers may require verification.</div>',
    unsafe_allow_html=True,
)
