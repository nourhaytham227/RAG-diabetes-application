import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import os
import numpy as np
from uuid import NAMESPACE_URL, uuid5
from dotenv import load_dotenv
from data_loader import load_documents

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH") 
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
N_RESULTS = 3
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def add_sources_to_collection():
    docs_path = input("Enter the path to the documents: ")
    sources = load_documents(docs_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    documents = []
    metadatas = []
    ids = []
    for source in sources:
        source_chunks = splitter.split_text(source["content"])
        documents.extend(source_chunks)
        metadatas.extend([{"source": source["source"]} for _ in source_chunks])
        ids.extend([str(uuid5(NAMESPACE_URL, chunk)) for chunk in source_chunks])
    if documents:
        collection.upsert(
            documents=documents,
            embeddings=get_embedding(documents),
            metadatas=metadatas,
            ids=ids,
        )
    print(f"Added {len(documents)} chunks to the collection.")

def query_collection_cosine(query):
    Context = ""
    query_embedding = get_embedding([query])
    similarities = []
    chunks = collection.get(include=["documents", "metadatas", "embeddings"])
    embeddings = chunks["embeddings"]
    if embeddings is None or len(embeddings) == 0:
        print("The collection has no embeddings. Add sources before querying.")
        return

    for i, chunk_embedding in enumerate(embeddings):
        similarities.append({
            "chunk_index": i,
            "similarity": compute_cosine_similarity(chunk_embedding, query_embedding[0]),
        })
    similarities.sort(key=lambda x: x['similarity'], reverse=True)
    
    for result in similarities[:N_RESULTS]:
        chunk_index = result["chunk_index"]
        Context = Context + chunks["documents"][chunk_index] + " | Source: " + str(chunks["metadatas"][chunk_index]["source"]+ "\n")
        
    return Context

def compute_cosine_similarity(chunk_embedding, query_embedding):
    chunk_embedding = np.asarray(chunk_embedding)
    query_embedding = np.asarray(query_embedding)
    dot_product = np.dot(chunk_embedding, query_embedding)
    norm_chunk = np.linalg.norm(chunk_embedding)
    norm_query = np.linalg.norm(query_embedding)
    denominator = norm_chunk * norm_query
    return float(dot_product / denominator) if denominator else 0.0

def get_embedding(text):
    return EMBEDDING_FUNCTION(text)



client = chromadb.PersistentClient(CHROMA_PATH, Settings(allow_reset=True))

collection = client.get_or_create_collection(
    name='new_collection',
    embedding_function=EMBEDDING_FUNCTION
)

if __name__ == "__main__":
    add_sources_to_collection()
    query = "What is diabetes?"
    context = query_collection_cosine(query)
    print(f"Context for query '{query}':\n{context}")








