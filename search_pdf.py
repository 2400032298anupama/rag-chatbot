from pypdf import PdfReader

reader = PdfReader("test.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

chunks = []
size = 300
for i in range(0, len(text), size):
    chunks.append(text[i:i + size])

stop_words = ["what", "is", "a", "the", "an", "of", "how", "do", "does", "to", "in"]
question = input("Ask a question: ").lower().replace("?", "")
q_words = [w for w in question.split() if w not in stop_words]

best_chunk = ""
best_score = 0
for chunk in chunks:
    score = 0
    for word in q_words:
        if word in chunk.lower():
            score += 1
    if score > best_score:
        best_score = score
        best_chunk = chunk

print("Best chunk:")
print(best_chunk)