from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vec = model.encode("How do I reset my password?")
print(vec.shape)   # expect (384,)