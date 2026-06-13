# 🎬 YouTube Video Q&A with RAG

A Retrieval-Augmented Generation (RAG) application that allows users to chat with any YouTube video using its transcript.

The application automatically:

- Extracts the video transcript
- Generates a concise summary
- Creates embeddings using HuggingFace models
- Stores transcript chunks in FAISS
- Answers user questions using Groq LLM + LangChain
- Provides clickable timestamp sources for every response

---

## 🚀 Features

### 📹 YouTube Transcript Processing
- Accepts any YouTube video URL
- Fetches transcript automatically
- Supports transcript-based retrieval

### 📝 AI Video Summary
- Generates a concise summary of the video
- Highlights key discussion points
- Uses Groq's Llama 3.1 model

### 🔍 Retrieval-Augmented Generation (RAG)
- Transcript is chunked into semantic sections
- Embeddings generated using Sentence Transformers
- FAISS used for fast vector similarity search

### 💬 Interactive Chatbot
- Ask questions about the video content
- Answers generated strictly from transcript context
- Prevents hallucinations using retrieval grounding

### ⏱ Timestamp-Based Sources
- Every answer includes source timestamps
- Clickable links jump directly to the relevant video segment

### 🎨 Modern Streamlit UI
- Responsive card-based design
- Embedded YouTube player
- Chat-style conversation interface

---

## 🛠 Tech Stack

| Component | Technology |
|------------|------------|
| Frontend | Streamlit |
| LLM | Groq (Llama 3.1 8B Instant) |
| Framework | LangChain |
| Embeddings | HuggingFace Sentence Transformers |
| Vector Database | FAISS |
| Transcript Source | YouTube Transcript API |
| Environment Management | python-dotenv |

---

## 📂 Project Structure

```text
youtube-rag/
│
├── app.py
├── .env
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/youtube-rag.git

cd youtube-rag
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate:

Windows

```bash
venv\Scripts\activate
```

Linux/Mac

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

https://console.groq.com

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your browser:

```text
http://localhost:8501
```

---

## 📖 How It Works

### Step 1: User Inputs YouTube URL

```text
https://www.youtube.com/watch?v=VIDEO_ID
```

### Step 2: Transcript Extraction

- Transcript fetched using YouTube Transcript API
- Each transcript segment contains:
  - Text
  - Start timestamp
  - Duration

### Step 3: Chunking

Transcript is divided into overlapping chunks.

```text
Chunk 1
Chunk 2
Chunk 3
...
```

Each chunk stores:

```python
{
    "start": timestamp_start,
    "end": timestamp_end
}
```

### Step 4: Embedding Generation

Using:

```python
sentence-transformers/all-MiniLM-L6-v2
```

Embeddings are generated for every transcript chunk.

### Step 5: Vector Storage

Embeddings are stored in:

```text
FAISS Vector Database
```

### Step 6: Retrieval

Relevant transcript chunks are retrieved for the user's question.

### Step 7: Answer Generation

Groq Llama 3.1 generates an answer using only retrieved transcript context.

### Step 8: Source Attribution

Answer is accompanied by:

```text
⏱ 03:25
⏱ 07:42
⏱ 12:10
```

Users can click timestamps to jump directly to those moments in the video.

---

## 🧠 Example Workflow

### Input

```text
What are the main points discussed in the video?
```

### Output

```text
The speaker discusses Retrieval-Augmented Generation,
vector databases, and prompt engineering techniques...
```

### Sources

```text
⏱ 02:10
⏱ 04:35
⏱ 08:12
```

---

## 📦 Key LangChain Components Used

### Document

```python
Document
```

Stores transcript chunks and metadata.

### Retriever

```python
vector_store.as_retriever()
```

Finds relevant chunks.

### RunnableParallel

```python
RunnableParallel
```

Handles retrieval and response generation.

### PromptTemplate

```python
PromptTemplate
```

Constrains the LLM to transcript-only answers.

### StrOutputParser

```python
StrOutputParser
```

Parses final LLM output.

---

## 🔮 Future Improvements

- Multi-language transcript support
- Conversation memory
- PDF export of summaries
- Hybrid search (BM25 + Vector Search)
- Video chapter generation
- Speaker identification
- Multiple video knowledge base
- YouTube playlist ingestion

---

## 📸 Demo Features

✅ Video Summary

✅ Transcript Retrieval

✅ Semantic Search

✅ Groq LLM Integration

✅ HuggingFace Embeddings

✅ FAISS Vector Store

✅ Timestamp-Based Citations

✅ Streamlit Interface

---

## 👨‍💻 Author

Built using:

- LangChain
- Groq
- HuggingFace
- FAISS
- Streamlit

A practical RAG project demonstrating transcript-based question answering over YouTube videos.
