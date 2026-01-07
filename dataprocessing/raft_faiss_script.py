import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from cleantext import clean


# RAG ranking

def dense_retrieval(query, index, metadata, top_k):
    try:
        query_embedding = retriever.encode([query])

        _, indices = index.search(np.array(query_embedding, dtype = "float32"), top_k) # Nearest Neighbor
        print(indices)
        retrieved_docs = [metadata[i]["text"] for i in indices[0]]

        # print("Retrieved Documents:", retrieved_docs)

        print("Documents Retrieved Successfully! - Dense R")
        # print("Retrieved Documents Dense: ",retrieved_docs)
        return retrieved_docs
    except Exception as e:
        print("error in dense retrieval")
        print(e)


def get_metadata(metadata_file):
     # Load metadata from JSONL
    metadata = list()
    with open(metadata_file, "r") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())  # Parse each line as JSON
                if isinstance(entry, list):  # Handle unexpected nested lists
                    metadata.extend(entry)
                elif isinstance(entry, dict):  # Normal case
                    metadata.append(entry)
                else:
                    print(f"Skipping unexpected entry type: {type(entry)}")
            except json.JSONDecodeError as e:
                print(f"Skipping invalid JSON line: {line.strip()} (Error: {e})")

    # Validate metadata structure
    if not all(isinstance(entry, dict) and "text" in entry for entry in metadata):
        raise ValueError("Metadata entries must be dictionaries with a 'text' key.")
    return metadata


def create_vector_db_from_jsonl(metadata_file, index_file):
    try:
       
        metadata = get_metadata(metadata_file)
        # Initialize embedding model
        print("Initializing embedding model...")
        # model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
        # model = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
        # model = SentenceTransformer("intfloat/multilingual-e5-large")

        # Generate embeddings for each chunk's text
        print("Generating embeddings for metadata...")
        embeddings = []
        for entry in metadata:
            try:
                # clean text
                text = entry["text"]
                text = clean(text, lang='de', lower=False, no_line_breaks=True, no_punct=True).replace("|","")
                text = "query: " + text # for e5_large
                embeddings.append(model.encode(text))
            except KeyError:
                print(f"Skipping entry without 'text': {entry}")

        embeddings = np.array(embeddings, dtype="float32")  # Convert to NumPy array

        # Create FAISS index
        print("Creating e5-large FAISS index...")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))

        # Save FAISS index
        print(f"Saving FAISS index to {index_file}...")
        faiss.write_index(index, index_file)

        print("FAISS index created and saved successfully.")

    except Exception as e:
        raise RuntimeError(f"Error creating FAISS index: {e}")


metadata_file = "/home/hpc/b216dc/b216dc18/faullm/dataprocessing/raft_fau_chunks.jsonl"
create_vector_db_from_jsonl(metadata_file, "/home/hpc/b216dc/b216dc18/faullm/dataprocessing/FAISS_e5_large.index")
print("done")
