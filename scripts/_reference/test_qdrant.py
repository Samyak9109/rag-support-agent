from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

# 1. extract
reader = PdfReader("scripts/sample.pdf")
text = "\n".join(page.extract_text() for page in reader.pages)

# 2. chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_text(text)
print(f"total chunks: {len(chunks)}")

# 3. embed
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(chunks)

# 4. push to qdrant
client = QdrantClient(url="http://localhost:6333")
client.recreate_collection(
    collection_name="test_docs",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
points = [
    PointStruct(id=i, vector=vec.tolist(), payload={"text": chunk})
    for i, (vec, chunk) in enumerate(zip(vectors, chunks))
]
client.upsert(collection_name="test_docs", points=points)

# 5. search
query = "How do I reset my password?"
query_vec = model.encode(query).tolist()

results = client.query_points(
    collection_name="test_docs",
    query=query_vec,
    limit=3,
).points

for r in results:
    print(r.score, r.payload["text"][:100])