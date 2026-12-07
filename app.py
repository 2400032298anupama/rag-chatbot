import time
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai

st.title("RAG Chatbot: Chat with your PDF")


@st.cache_resource
def load_models():
    return SentenceTransformer("all-MiniLM-L6-v2"), genai.Client()


embedder, client = load_models()


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**Page {s['page']}** (match score: {s['score']:.2f})")
            st.write(s["text"])


uploaded = st.sidebar.file_uploader("Upload a PDF", type="pdf")
source = uploaded if uploaded is not None else "test.pdf"
source_name = uploaded.name if uploaded is not None else "test.pdf"

# Rebuild chunks only when the PDF changes
if st.session_state.get("source_name") != source_name or "chunk_pages" not in st.session_state:
    reader = PdfReader(source)
    chunks = []
    chunk_pages = []
    size = 500
    overlap = 100
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for i in range(0, len(page_text), size - overlap):
            piece = page_text[i:i + size]
            if piece.strip():
                chunks.append(piece)
                chunk_pages.append(page_number)

    if not chunks:
        st.error("No text found in this PDF (it may be a scanned image). Try another PDF.")
        st.stop()

    st.session_state.chunks = chunks
    st.session_state.chunk_pages = chunk_pages
    st.session_state.chunk_embeddings = embedder.encode(chunks)
    st.session_state.source_name = source_name
    st.session_state.messages = []

st.caption(f"Chatting with: {source_name}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask a question about the PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    q_embedding = embedder.encode(question)
    scores = util.cos_sim(q_embedding, st.session_state.chunk_embeddings)[0]
    top = scores.argsort(descending=True)[:2]

    sources = []
    for i in top:
        i = int(i)
        sources.append({
            "page": st.session_state.chunk_pages[i],
            "score": float(scores[i]),
            "text": st.session_state.chunks[i],
        })
    context = "\n\n".join(s["text"] for s in sources)

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    answer = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            answer = response.text
            break
        except Exception as e:
            st.warning(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(5)
    if answer is None:
        answer = "Sorry, Gemini is busy right now. Try again in a minute."

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    with st.chat_message("assistant"):
        st.write(answer)
        show_sources(sources)