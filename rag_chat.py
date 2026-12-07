from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai

# 1. Load PDF
reader = PdfReader("test.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

# 2. Chunking with overlap
chunks = []
size = 500
overlap = 100
for i in range(0, len(text), size - overlap):
    chunks.append(text[i:i + size])

# 3. Embeddings
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embedder.encode(chunks)

# 4. Gemini client
client = genai.Client()

while True:
    question = input("\nAsk a question (or type exit): ")
    if question.lower() == "exit":
        break

    # 5. Retrieval: find the 2 best chunks
    q_embedding = embedder.encode(question)
    scores = util.cos_sim(q_embedding, chunk_embeddings)[0]
    top = scores.argsort(descending=True)[:2]
    context = "\n\n".join(chunks[int(i)] for i in top)

        # 6. Generation (retry if server is busy)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    answer = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
            )
            answer = response.text
            break
        except Exception as e:
            print("Server busy, trying again in 5 seconds...")
            time.sleep(5)
    if answer is None:
        answer = "Sorry, Gemini is busy right now. Try again in a minute."
    print("\nAnswer:", answer)
    