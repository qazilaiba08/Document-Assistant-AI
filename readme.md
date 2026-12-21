# Streamlit AI Document Assistant

A simple document Q&A app built with Streamlit. It supports local PDF, DOCX, TXT and Markdown uploads, plus shared Google Drive file/folder links.

## Features

- Extracts text from PDF, DOCX, TXT and MD files.
- Keeps the filename and PDF page number where available.
- Splits text into overlapping chunks and reports the number of chunks created.
- Creates Sentence Transformers embeddings and stores them with chunk metadata.
- Uses FAISS for semantic similarity search.
- Combines semantic search with simple keyword matching (hybrid search).
- Sends retrieved chunks to Groq and instructs the model to answer only from that context.
- Displays the retrieved source filename, page number (when available), text and scores.
- Caches the embedding model and keeps the document index in Streamlit session state so embeddings are not recreated for each question.

## 1. Create an environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

## 2. Install packages

```bash
pip install -r requirements.txt
```

## 3. Add your Groq API key

Create this file:

```text
.streamlit/secrets.toml
```

Add your key:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Do not commit `secrets.toml` to Git. The app also checks the `GROQ_API_KEY` environment variable as a fallback.

## 4. Run the app

```bash
streamlit run app.py
```

## Google Drive notes

Paste a Google Drive file or folder sharing link. The files must be accessible to the app (for example, set General access to **Anyone with the link**). Only PDF, DOCX, TXT and MD files are processed. Google Drive folder download behavior depends on the folder's sharing permissions and Drive's current download limits.

## How it works

1. **Extract:** Each supported file is passed to its own extraction function.
2. **Chunk:** Text is split into character-based chunks. The overlap helps preserve context across chunk boundaries.
3. **Embed once:** Sentence Transformers converts each chunk into a normalized vector. The vectors and metadata are stored in the session's document store.
4. **Index:** FAISS stores the vectors and searches them using inner product, which is cosine similarity because vectors are normalized.
5. **Hybrid search:** The app combines semantic similarity (70%) and keyword overlap (30%).
6. **Answer:** The top chunks are sent to Groq as context. The system prompt tells the model not to use information outside that context.
7. **Sources:** The retrieved chunks are shown under each answer.

## Important limitations

- PDF page numbers are available per page. DOCX, TXT and MD do not have dependable page boundaries, so their page number is shown as unavailable.
- The simple keyword score uses word overlap, not a full search engine.
- The FAISS index and embeddings are held in Streamlit session state. They are reused while that session is active; restarting the app or opening a new session requires processing the documents again.
- Scanned/image-only PDFs need OCR, which is not included.
- Google Drive links must be downloadable by `gdown`; private files requiring interactive Google sign-in are not supported by this simple version.
