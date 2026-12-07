import time
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai

st.title("RAG Chatbot: Chat with your PDF")


@st.cache_resource
def load_everything():
    reader = PdfReader("test.pdf")
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"

    chunks = []
    size = 500
    overlap = 100
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i + size])

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    chunk_embeddings = embedder.encode(chunks)
    client = genai.Client()
    return chunks, embedder, chunk_embeddings, client


chunks, embedder, chunk_embeddings, client = load_everything()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question about the PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    q_embedding = embedder.encode(question)
    scores = util.cos_sim(q_embedding, chunk_embeddings)[0]
    top = scores.argsort(descending=True)[:2]
    context = "\n\n".join(chunks[int(i)] for i in top)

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

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)