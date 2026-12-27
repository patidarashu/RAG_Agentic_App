
import streamlit as st
from datetime import datetime

from rag_up import (
    check_ollama,
    load_knowledge_base,
    retrieve,
    generate_answer
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Ashish AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* =========================================
   MAIN APPLICATION
========================================= */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0f172a !important;
    color: #f8fafc !important;
}

.block-container {
    max-width: 1100px;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

/* =========================================
   TOP HEADER
========================================= */

header[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background-color: #0f172a !important;
}

/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background-color: #111827 !important;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Sidebar reopen button */

[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    background-color: #1e293b !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
    z-index: 999999 !important;
}

[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
    background-color: #1e293b !important;
    color: #ffffff !important;
    border: none !important;
}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {
    color: #ffffff !important;
    stroke: #ffffff !important;
}

[data-testid="stSidebarCollapsedControl"] svg *,
[data-testid="collapsedControl"] svg * {
    stroke: #ffffff !important;
    fill: none !important;
}

/* =========================================
   HEADINGS AND TEXT
========================================= */

h1, h2, h3, h4, p, label {
    color: #f8fafc !important;
}

/* =========================================
   BUTTONS
========================================= */

.stButton > button {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    min-height: 50px;
    font-weight: 500 !important;
    transition: all 0.2s ease;
}

.stButton > button p,
.stButton > button span {
    color: #f8fafc !important;
}

.stButton > button:hover {
    background-color: #2563eb !important;
    border-color: #3b82f6 !important;
}

/* =========================================
   CHAT MESSAGES
========================================= */

[data-testid="stChatMessage"] {
    background-color: #1e293b !important;
    border-radius: 14px !important;
    padding: 15px !important;
    margin-bottom: 12px !important;
}

/* =========================================
   CHAT INPUT CONTAINER
========================================= */

[data-testid="stChatInput"] {
    background-color: #1e293b !important;
    border: 1px solid #475569 !important;
    border-radius: 16px !important;
    padding: 6px 10px !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.20) !important;
}

/* Remove default inner backgrounds */

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"] {
    background-color: #1e293b !important;
    border: none !important;
    box-shadow: none !important;
}

/* Typed text */

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus,
[data-testid="stChatInput"] [data-baseweb="textarea"] textarea {
    background-color: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #60a5fa !important;
    font-size: 16px !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

/* Placeholder text */

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
    opacity: 1 !important;
}

/* Send button */

[data-testid="stChatInput"] button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
}

[data-testid="stChatInput"] button:hover {
    background-color: #3b82f6 !important;
}

[data-testid="stChatInput"] button svg {
    color: #ffffff !important;
    stroke: #ffffff !important;
}

/* =========================================
   STATUS / SUCCESS MESSAGES
========================================= */

[data-testid="stAlert"] {
    background-color: #172033 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #e2e8f0 !important;
}

/* Sidebar status boxes */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #172033 !important;
    border: 1px solid #334155 !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    background-color: transparent !important;
}

/* =========================================
   CODE BLOCKS / MODEL NAMES
========================================= */

[data-testid="stCodeBlock"],
[data-testid="stCodeBlock"] pre,
[data-testid="stCodeBlock"] code,
.stCode,
.stCode pre {
    background-color: #1e293b !important;
    color: #93c5fd !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

/* =========================================
   EXPANDERS
========================================= */

[data-testid="stExpander"] {
    background-color: #172033 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #f8fafc !important;
}

/* =========================================
   OTHER INPUT FIELDS
========================================= */

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: #1e293b !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
}

/* =========================================
   DIVIDERS
========================================= */

hr {
    border-color: #334155 !important;
}

/* =========================================
   SCROLLBAR
========================================= */

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background-color: #0f172a;
}

::-webkit-scrollbar-thumb {
    background-color: #334155;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background-color: #475569;
}

</style>
""", unsafe_allow_html=True)

# ---------------- END CUSTOM CSS ----------------

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "sources" not in st.session_state:
    st.session_state.sources = {}


# ---------------- LOAD KNOWLEDGE BASE ----------------

@st.cache_resource
def initialize_rag():
    return load_knowledge_base()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🧠 Ashish AI")
    st.caption("Personal Knowledge Assistant")

    st.divider()

    if check_ollama():
        st.success("Ollama Connected")
    else:
        st.error("Ollama Disconnected")

    st.markdown("### ⚙️ Configuration")

    st.write("**Chat Model**")
    st.code("qwen3:4b-instruct")

    st.write("**Embedding Model**")
    st.code("nomic-embed-text")

    st.write("**Architecture**")
    st.caption("Python · Ollama · RAG · Streamlit")

    st.divider()

    st.markdown("### 📚 Knowledge Base")

    try:
        chunks, vectors = initialize_rag()
        st.success(f"{len(chunks)} sections indexed")

        documents = sorted(set(
            chunk["source"] for chunk in chunks
        ))

        for document in documents:
            st.write(f"📄 {document}")

    except Exception as error:
        chunks, vectors = None, None
        st.error(f"Knowledge loading failed: {error}")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.sources = {}
        st.rerun()

    st.caption("Powered by local Ollama models")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">Hello, Ashish! 👋</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask anything about your professional profile, '
    'experience, skills and projects.</div>',
    unsafe_allow_html=True
)

st.write("")


# ---------------- SUGGESTED QUESTIONS ----------------

if not st.session_state.messages:

    st.markdown("### Suggested Questions")

    suggestions = [
        "Where does Ashish currently work?",
        "What is his Role?",
        "What are his key responsibilities?",
        "Which technical skills does he have?",
    ]

    columns = st.columns(2)

    for index, suggestion in enumerate(suggestions):
        with columns[index % 2]:
            if st.button(
                suggestion,
                use_container_width=True,
                key=f"suggestion_{index}"
            ):
                st.session_state.pending_question = suggestion
                st.rerun()


# ---------------- DISPLAY CHAT HISTORY ----------------

for index, message in enumerate(st.session_state.messages):

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            sources = st.session_state.sources.get(index, [])

            if sources:
                with st.expander("📚 View retrieved sources"):
                    for source in sources:
                        st.caption(
                            f"{source['source']} · "
                            f"Score: {source['score']:.3f}"
                        )
                        st.markdown(source["content"])


# ---------------- USER INPUT ----------------

question = st.chat_input("Ask your knowledge base anything...")

if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")


# ---------------- PROCESS QUESTION ----------------

if question:

    if chunks is None:
        st.error("Knowledge base is not available. Check Ollama and your documents.")

    elif not check_ollama():
        st.error("Ollama is not running. Start Ollama and try again.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching knowledge base..."):

                try:
                    results = retrieve(
                        question,
                        chunks,
                        vectors,
                        top_k=5
                    )

                    context = "\n\n".join(
                        item["content"] for item in results
                    )

                    history = "\n".join(
                        f"{m['role']}: {m['content']}"
                        for m in st.session_state.messages[-7:-1]
                    )

                    answer = generate_answer(
                        question,
                        context,
                        history
                    )

                    st.markdown(answer)

                    assistant_index = len(
                        st.session_state.messages
                    )

                    st.session_state.sources[assistant_index] = results

                    with st.expander("📚 View retrieved sources"):
                        for item in results:
                            st.caption(
                                f"{item['source']} · "
                                f"Score: {item['score']:.3f}"
                            )
                            st.markdown(item["content"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:
                    st.error(f"Something went wrong: {error}")
                    st.info("Check that Ollama and the required models are running.")
