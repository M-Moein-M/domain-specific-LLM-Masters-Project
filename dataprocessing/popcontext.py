# this script populates conversation turns with rag contex

import sys
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from cleantext import clean
import random
import tiktoken

ERROR_PHRASE = "@@__ERROR__WHILE_EXTENDING_CONTEXT##"

# RAG ranking
def dense_retrieval(query, index, metadata, top_k):
    try:
        query_embedding = retriever.encode([query])

        _, indices = index.search(np.array(query_embedding, dtype = "float32"), top_k) # Nearest Neighbor
        retrieved_docs = [metadata[i]["text"] for i in indices[0]]
        return retrieved_docs, indices
    except Exception as e:
        print(f"{ERROR_PHRASE} error in dense retrieval", e)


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


# create convo-chunk "database"
def combine_golden_rag_chunks(golden, convo_tokens, rag_ind):
    token_limit = 16_000 - convo_tokens
    # print("context limit is:", token_limit)
    P = 80  # P=100 means that golden document is present in 100% of the cases
    if random.uniform(0, 100) < P:  # keep golden doc
        token_count = golden["tokens"]  # initialize the count value by the golden tokens
        texts = set([golden["text"]])
        # print("keeping golden doc")
    else:
        token_count = 0
        texts = set()
        # print("dropped golden doc")

    random.shuffle(rag_ind) # shuffle the retrieved indices
    for i in rag_ind:
        parent_rag_id = metadata[i]["fk"]
        par = parents[parent_rag_id]
        t = par["tokens"]
        # print(f"retrieved doc has a parent with {t} tokens")
        if token_count + t <= token_limit and par["text"] not in texts:
            texts.add(par["text"])
            token_count += t
        if token_count >= token_limit:
            break  # end if the context is filled

    texts = list(texts)
    random.shuffle(texts)
    # print(f"{len(texts)} chunks constructed the context with {token_count} tokens")
    context = ""
    for text in texts:
        context = context + text + "\n"
    return context, token_count


def create_db(input_file, output_file):
    # db = dict()
    # input_file /home/hpc/b216dc/b216dc18/faullm/dataprocessing/fau_topics_convo/convos.jsonl
    # output_file /home/hpc/b216dc/b216dc18/faullm/dataprocessing/fau_topics_convo/context_populated_convos.jsonl
    with open(input_file, "r", encoding="utf-8") as convos ,\
        open(output_file, "w", encoding="utf- 8", buffering=20*1024*1024) as populated:
        entry = dict({"conversations": None})
        for convo in convos:
            convo = json.loads(convo)
            id = convo["id"]
            entry["id"] = id
            entry["conversations"] = convo["conversations"]
            try:
                # assert smallchunks.get(id) != None, f"for id {id}, no chunks are stored in smallchunks object"
                assert parents.get(id) != None, f"{ERROR_PHRASE} parent chunk for id {id} is not available in parents dict object"
                golden_chunks = parents[id]

                # select a random user-convo to add the context to
                usr_i = list()
                for i, turn in enumerate(entry["conversations"]):
                    if turn["role"] == "user":
                        usr_i.append(i)
                if not usr_i:
                    print("[skipped] no user conversation. id:", id)
                    continue
                # print(f"user index: {usr_i}")
                nr_ctx = max(round(len(usr_i)/10), 1) # 10% of the user conversation and at least one get extended with context
                usr_i = random.sample(usr_i, nr_ctx)
                # print(f"picked: {usr_i}")
                
                # calculate tokens before adding context
                squashed = ""
                for i, turn in enumerate(entry["conversations"]):
                    squashed += turn["content"]
                convo_tokens = len(enc.encode(squashed))
                
                for i in usr_i:
                    turn = entry["conversations"][i]
                    assert turn["role"] == "user", f"{ERROR_PHRASE} selected a non-user turn to populate with context"
                    rag_chunks, rag_ind = dense_retrieval("query: " + turn["content"], index, metadata, 10)  # low number of retrieved docs allows the context not to be full all the time
                    context, ctx_tokens = combine_golden_rag_chunks(golden_chunks, convo_tokens, rag_ind[0])
                    # entry["conversations"][i]["content"] = "Question: " + entry["conversations"][i]["content"] + "\n\n" + context
                    entry["conversations"][i]["content"] = f'Based on the following documents:\n\n{context} \n\nPlease answer the question: {entry["conversations"][i]["content"]}'

                entry["tokens"] = convo_tokens + ctx_tokens
                entry["convo_tokens"] = convo_tokens
                entry["context_tokens"] = ctx_tokens
            except KeyError as e:
                print(f"ERROR {e}: error in {id} {turn}\n")
            json.dump(entry, populated, ensure_ascii=False)
            populated.write("\n")


if __name__ == "__main__":
    metadata_file = "/home/hpc/b216dc/b216dc18/faullm/dataprocessing/raft_fau_chunks.jsonl"
    metadata = get_metadata(metadata_file)
    index = faiss.read_index("/home/hpc/b216dc/b216dc18/faullm/dataprocessing/FAISS_e5_large.index")
    # retriever = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-dot-v1")
    retriever = SentenceTransformer("intfloat/multilingual-e5-large")
    enc = tiktoken.get_encoding("o200k_base")

    # loading the parent chunks
    parents = dict()
    with open("/home/hpc/b216dc/b216dc18/faullm/dataprocessing/fau_topics_convo/chunks.jsonl", "r", encoding="utf-8") as chunksfile:
        for chunk in chunksfile:
            chunk = json.loads(chunk)
            id = chunk["id"]
            parents[id] = chunk


    print(sys.argv)
    assert len(sys.argv) == 3
    input_file = sys.argv[1]
    output_file = sys.argv[2]

    create_db(input_file, output_file)
