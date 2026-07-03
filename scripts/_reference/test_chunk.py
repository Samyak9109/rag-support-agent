from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

reader = PdfReader("scripts/sample.pdf")
text = "\n".join(page.extract_text() for page in reader.pages)

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_text(text)

print(f"total chunks: {len(chunks)}")
print(chunks[0])