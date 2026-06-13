# ============================================================
# RAG Pipeline — Streamlit UI
# - Embeddings : HuggingFace (sentence-transformers)
# - LLM        : ChatGroq
# - Vector DB  : FAISS
# - Source     : YouTube transcript (user-supplied video URL)
#
# Features:
#   1. URL input on the main screen (not the sidebar)
#   2. Auto-generated short video summary
#   3. Chatbot (RAG over transcript) below the summary
#   4. Each answer shows the timestamp(s) in the video it was
#      drawn from, with clickable jump-to links
#   5. Cleaner, card-based Streamlit UI
# ============================================================

import os
import streamlit as st
from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# ── Load env vars (.env file with GROQ_API_KEY) ──────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ============================================================
# PAGE CONFIG + LIGHT CUSTOM STYLING
# ============================================================

st.set_page_config(
    page_title="YouTube RAG Q&A",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2rem;
            max-width: 1100px;
        }
        .app-title {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 0.1rem;
        }
        .app-subtitle {
            color: #6b7280;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }
        .card {
            background-color: var(--secondary-background-color);
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            border: 1px solid rgba(128,128,128,0.15);
            margin-bottom: 1rem;
        }
        .card h4 {
            margin-top: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            background-color: rgba(99, 102, 241, 0.15);
            color: #6366f1;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .src-chip {
            display: inline-block;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            background-color: rgba(34, 197, 94, 0.12);
            color: #16a34a;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 0.15rem 0.3rem 0.15rem 0;
            text-decoration: none;
            border: 1px solid rgba(34, 197, 94, 0.25);
        }
        .src-chip:hover {
            background-color: rgba(34, 197, 94, 0.22);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================

def extract_video_id(url: str) -> str | None:
    """
    Extract the YouTube video ID from any common URL format:
      - https://www.youtube.com/watch?v=VIDEO_ID
      - https://youtu.be/VIDEO_ID
      - https://www.youtube.com/embed/VIDEO_ID
    Returns None if the ID can't be found.
    """
    url = url.strip()
    parsed = urlparse(url)

    # youtu.be/VIDEO_ID
    if parsed.netloc in ("youtu.be", "www.youtu.be"):
        return parsed.path.lstrip("/").split("/")[0] or None

    # youtube.com/watch?v=VIDEO_ID  or  /embed/VIDEO_ID
    if "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]
        # /embed/VIDEO_ID or /v/VIDEO_ID
        parts = parsed.path.lstrip("/").split("/")
        if len(parts) >= 2 and parts[0] in ("embed", "v"):
            return parts[1]

    return None


def format_timestamp(seconds: float) -> str:
    """Convert seconds -> 'M:SS' or 'H:MM:SS' string."""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


# ============================================================
# CACHED RESOURCES
# st.cache_resource keeps these alive across reruns so we
# don't re-download/re-embed/re-summarize every keystroke.
# ============================================================

@st.cache_resource
def load_embeddings():
    """Load HuggingFace embedding model once (downloads on first run)."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm():
    """Instantiate the ChatGroq LLM once."""
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0.2, api_key=GROQ_API_KEY)


@st.cache_resource(show_spinner=False)
def fetch_transcript_snippets(video_id: str):
    """Fetch the raw transcript snippets (text + start time) for a video."""
    ytt_api = YouTubeTranscriptApi()
    transcript_obj = ytt_api.fetch(video_id, languages=["en"])
    return [
        {"text": snippet.text, "start": float(snippet.start), "duration": float(snippet.duration)}
        for snippet in transcript_obj
    ]


def transcript_to_text(snippets) -> str:
    """Plain concatenated transcript text (used for summarization)."""
    return " ".join(s["text"] for s in snippets)


def build_chunks_with_timestamps(snippets, chunk_size=1000, chunk_overlap=200):
    """
    Group consecutive transcript snippets into ~chunk_size character
    Documents, tagging each chunk with the start/end timestamp (in
    seconds) of the video segment it covers. A small character overlap
    is carried over between chunks for retrieval continuity.
    """
    docs = []
    current_text = ""
    current_start = None
    current_end = 0.0

    for snip in snippets:
        if current_start is None:
            current_start = snip["start"]

        current_text = f"{current_text} {snip['text']}".strip()
        current_end = snip["start"] + snip["duration"]

        if len(current_text) >= chunk_size:
            docs.append(Document(
                page_content=current_text,
                metadata={"start": current_start, "end": current_end},
            ))
            # carry a small overlap forward for context continuity
            overlap_text = current_text[-chunk_overlap:] if chunk_overlap else ""
            current_text = overlap_text
            current_start = current_end

    if current_text.strip():
        docs.append(Document(
            page_content=current_text.strip(),
            metadata={"start": current_start, "end": current_end},
        ))

    return docs


@st.cache_resource(show_spinner=False)
def build_qa_chain(video_id: str, snippets):
    """
    Build the retrieval-augmented QA chain for a given video's transcript.
    Returns a chain that, given a question string, outputs:
        {"answer": str, "sources": [Document, ...]}
    Cached per video_id so it only rebuilds when the video changes.
    """
    chunks = build_chunks_with_timestamps(snippets, chunk_size=1000, chunk_overlap=200)

    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    prompt = PromptTemplate(
        template="""
          You are a helpful assistant answering questions about a YouTube video.
          Answer ONLY from the provided transcript context below.
          Each context segment is prefixed with its timestamp, e.g. [3:25].
          If the context is insufficient, just say you don't know.

          Context:
          {context}

          Question: {question}

          Answer concisely. You do not need to repeat the timestamps in your
          answer text — they will be shown separately as sources.
        """,
        input_variables=["context", "question"]
    )

    llm = load_llm()

    def format_docs(retrieved_docs):
        return "\n\n".join(
            f"[{format_timestamp(d.metadata.get('start', 0))}] {d.page_content}"
            for d in retrieved_docs
        )

    retrieve_step = RunnableParallel({
        "context_docs": retriever,
        "question": RunnablePassthrough(),
    })

    answer_step = RunnableLambda(
        lambda x: {"context": format_docs(x["context_docs"]), "question": x["question"]}
    ) | prompt | llm | StrOutputParser()

    main_chain = retrieve_step | RunnableParallel({
        "answer": answer_step,
        "sources": RunnableLambda(lambda x: x["context_docs"]),
    })

    return main_chain


@st.cache_resource(show_spinner=False)
def generate_summary(video_id: str, transcript: str) -> str:
    """Generate a short summary of the video from its transcript."""
    llm = load_llm()

    # Keep the prompt within a safe context size for the model
    max_chars = 12000
    excerpt = transcript[:max_chars]

    summary_prompt = PromptTemplate(
        template="""
          You are a helpful assistant that writes concise video summaries.
          Based ONLY on the transcript excerpt below, write a short summary
          of the video in 4-6 sentences, followed by 3-5 bullet points
          covering the key topics discussed.

          Transcript:
          {transcript}

          Summary:
        """,
        input_variables=["transcript"]
    )

    chain = summary_prompt | llm | StrOutputParser()
    return chain.invoke({"transcript": excerpt})


# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="app-title">🎬 YouTube Video Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Paste a YouTube link to get an instant summary, '
    'then chat with the video using RAG + Groq. Answers include the '
    'timestamps they were drawn from.</div>',
    unsafe_allow_html=True,
)

# ============================================================
# URL INPUT (MAIN SCREEN)
# ============================================================

with st.container():
    col1, col2 = st.columns([5, 1])
    with col1:
        yt_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
    with col2:
        load_clicked = st.button("Load video", use_container_width=True, type="primary")

st.markdown(
    '<span class="badge">Model: llama-3.1-8b-instant</span>'
    '<span class="badge">Embeddings: all-MiniLM-L6-v2</span>',
    unsafe_allow_html=True,
)
st.divider()

if not yt_url.strip():
    st.info("👆 Paste a YouTube video URL above and click **Load video** to get started.")
    st.stop()

video_id = extract_video_id(yt_url)
if not video_id:
    st.error("❌ Couldn't extract a video ID from that URL. Please paste a valid YouTube link.")
    st.stop()

video_id = video_id.strip()

# Reset chat history if a new video is loaded
if st.session_state.get("active_video_id") != video_id:
    st.session_state.active_video_id = video_id
    st.session_state.messages = []

# ============================================================
# LOAD TRANSCRIPT, SUMMARY, AND BUILD QA CHAIN
# ============================================================

try:
    with st.spinner("📥 Fetching transcript…"):
        snippets = fetch_transcript_snippets(video_id)
        transcript_text = transcript_to_text(snippets)

    with st.spinner("🧠 Generating summary…"):
        summary = generate_summary(video_id, transcript_text)

    with st.spinner("🔍 Building vector index…"):
        chain = build_qa_chain(video_id, snippets)

except TranscriptsDisabled:
    st.error("❌ No captions available for this video. Try a different video.")
    st.stop()
except NoTranscriptFound:
    st.error("❌ No English transcript found for this video.")
    st.stop()
except Exception as e:
    st.error(f"❌ Failed to load video: {e}")
    st.stop()

# ============================================================
# VIDEO + SUMMARY SECTION
# ============================================================

col_video, col_summary = st.columns([1, 1.4])

with col_video:
    st.video(f"https://www.youtube.com/watch?v={video_id}")

with col_summary:
    st.markdown(
        f'<div class="card"><h4>📝 Video Summary</h4>{summary}</div>',
        unsafe_allow_html=True,
    )

st.divider()

# ============================================================
# CHATBOT SECTION
# ============================================================

st.subheader("💬 Ask questions about this video")


def render_sources(sources, video_id):
    """Render deduplicated, sorted timestamp chips linking back to the video."""
    seen = set()
    chips = []
    for doc in sources:
        start = doc.metadata.get("start", 0)
        key = round(start)
        if key in seen:
            continue
        seen.add(key)
        label = format_timestamp(start)
        link = f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"
        chips.append(f'<a class="src-chip" href="{link}" target="_blank">⏱ {label}</a>')

    chips.sort(key=lambda c: c)  # already in retrieval order; keep as-is mostly
    if chips:
        st.markdown(
            "<div><b>Sources:</b><br>" + "".join(chips) + "</div>",
            unsafe_allow_html=True,
        )


if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"], video_id)

# Chat input
if question := st.chat_input("Ask a question about the video…"):

    st.session_state.messages.append({"role": "user", "content": question, "sources": None})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = chain.invoke(question)
            answer = result["answer"]
            sources = result["sources"]
        st.markdown(answer)
        render_sources(sources, video_id)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})