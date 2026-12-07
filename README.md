# RAG Chatbot: Chat with Documents

A beginner-friendly Retrieval-Augmented Generation (RAG) chatbot that answers questions from a PDF using only the document's content.

## How it works
1. **Load** the PDF text (pypdf)
2. **Chunk** the text (500 characters, 100 overlap)
3. **Embed** chunks with sentence-transformers (all-MiniLM-L6-v2)
4. **Retrieve** the 2 most similar chunks for a question
5. **Generate** a grounded answer with the Gemini API
   (answers "I don't know" if the context has no answer)

## Tech stack
Python, pypdf, sentence-transformers, google-genai (Gemini API)

## Setup
1. `python -m venv venv` and activate it
2. `pip install pypdf sentence-transformers google-genai`
3. Set your key: `$env:GEMINI_API_KEY="your key"` (PowerShell)
4. Put your PDF as `test.pdf`
5. Run `python rag_chat.py`

## Scope and next steps
This is a core RAG pipeline (MVP). Planned: citations, a web UI (Streamlit), a vector database, and evaluation.
## Scope and next steps
Core RAG pipeline with a Streamlit chat UI (`streamlit run app.py`). Planned: citations, a vector database, and evaluation.
## Features
- Upload your own PDF in the browser (Streamlit sidebar)
- Answers only from the document, says "I don't know" otherwise
- Source citations: page number, match score and the retrieved text

## Scope and next steps
Core RAG pipeline with a Streamlit UI (`streamlit run app.py`). Planned: a vector database, evaluation set, and support for scanned PDFs.
