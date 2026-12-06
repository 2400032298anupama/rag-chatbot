from pypdf import PdfReader

reader = PdfReader("test.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

chunks = []
size = 300
for i in range(0, len(text), size):
    chunks.append(text[i:i + size])

print("Total chunks:", len(chunks))
print(chunks[0])