from pypdf import PdfReader

reader = PdfReader("test.pdf")
print("Pages:", len(reader.pages))
print(reader.pages[0].extract_text())