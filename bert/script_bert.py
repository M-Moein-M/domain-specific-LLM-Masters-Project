# this will train and save the bertopic model

from bertopic import BERTopic
from cuml.cluster import HDBSCAN
from cuml.manifold import UMAP
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer

from sklearn.feature_extraction.text import CountVectorizer
from tqdm.auto import tqdm
import json

def load_squash_deduped_docs():
    docs = list()
    # /home/hpc/b216dc/b216dc18/faullm/dataprocessing/sandbox/fau/output/dedup_process-0000.json
    # /home/hpc/b216dc/b216dc18/faullm/dataprocessing/sandbox/fau/output/dedup_process-SHUF.json
    with open("/home/vault/b216dc/b216dc18/dataset/chunks4096/fau_topic/chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs.append("query: "+ doc['text'])
        print(f"{len(docs)} documents loaded", flush=True)
    return docs


docs = load_squash_deduped_docs()


# representation_model = KeyBERTInspired()
representation_model = MaximalMarginalRelevance(diversity=0.5)


umap_model = UMAP(n_components=5, n_neighbors=15, min_dist=0.0)
hdbscan_model = HDBSCAN(min_samples=50, gen_min_span_tree=True, prediction_data=True)

# stop words 2 approaches
vectorizer_model = CountVectorizer(stop_words="english")
ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)


# load large-e5-embedding
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer("intfloat/multilingual-e5-large")


# topic_model = BERTopic(representation_model=representation_model, calculate_probabilities=True, nr_topics=20)
topic_model = BERTopic(embedding_model=embedding_model,
                       representation_model=representation_model,
                       low_memory=True,
                    #    calculate_probabilities=True,
                       umap_model=umap_model,
                       hdbscan_model=hdbscan_model,
                       # vectorizer_model=vectorizer_model,
                       ctfidf_model=ctfidf_model,
                      )
print("fitting the model", flush=True)
topics, probs = topic_model.fit_transform(docs)
print("finished training", flush=True)
topic_model.save("bert_model_serialization_182K", serialization="safetensors", save_ctfidf=True)
print("saved model!")
