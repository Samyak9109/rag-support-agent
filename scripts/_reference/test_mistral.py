import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv

load_dotenv(dotenv_path="/home/samyakjain/Codes/GenAI/rag-support-agent/.env")

# 1. extract + chunk (reuse same doc)
reader = PdfReader("scripts/sample.pdf")
text = "\n".join(page.extract_text() for page in reader.pages)
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_text(text)

# 2. embed + search (qdrant already has "test_docs" collection from last script)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = QdrantClient(url="http://localhost:6333")

query = "How do I reset my password?"   # change to match your doc content
query_vec = model.encode(query).tolist()

results = client.query_points(
    collection_name="test_docs",
    query=query_vec,
    limit=3,
).points

context = "\n\n".join([r.payload["text"] for r in results])

# 3. generate grounded answer
llm = ChatMistralAI(
    model="mistral-small-latest",
    api_key=os.getenv("MISTRAL_API_KEY"),
)

prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say exactly: "I don't know."

Context:
{context}

Question: {query}

Answer:"""

response = llm.invoke(prompt)
print("QUESTION:", query)
print("ANSWER:", response.content)