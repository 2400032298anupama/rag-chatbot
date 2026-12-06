from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util

reader = PdfReader("test.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

chunks = []
size = 500
overlap = 100
for i in range(0, len(text), size - overlap):
    chunks.append(text[i:i + size])

model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = model.encode(chunks)

question = input("Ask a question: ")
q_embedding = model.encode(question)

scores = util.cos_sim(q_embedding, chunk_embeddings)[0]
best = int(scores.argmax())

print("Best chunk:")
print(chunks[best])