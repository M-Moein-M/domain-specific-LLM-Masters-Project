# Adapting Large Language Models to the University Domain

## Abstract

This project presents a comprehensive pipeline for adapting Large Language Models (LLMs) to university-specific domains. The framework encompasses the complete lifecycle of domain adaptation, including data processing, text chunking, deduplication, topic modeling, synthetic data generation, and model fine-tuning. The implementation leverages state-of-the-art techniques such as RAFT (Retrieval Augmented Fine-Tuning), BERTopic for topic discovery, and Axolotl for efficient model training with selective layer unfreezing.

## Table of Contents

- [Introduction](#introduction)
- [Project Structure](#project-structure)
- [Pipeline Overview](#pipeline-overview)
- [Modules](#modules)
  - [Data Processing](#data-processing)
  - [Text Chunking](#text-chunking)
  - [Deduplication](#deduplication)
  - [Topic Modeling](#topic-modeling)
  - [Batch Inference](#batch-inference)
  - [Model Training](#model-training)
- [Technical Requirements](#technical-requirements)
- [Usage](#usage)
- [Citation](#citation)
- [License](#license)

## Introduction

Domain-specific adaptation of Large Language Models has emerged as a critical research area for improving model performance on specialized tasks. This project addresses the challenge of adapting general-purpose LLMs to the university domain, specifically targeting educational content from Friedrich-Alexander-Universität Erlangen-Nürnberg (FAU).

The pipeline implements a multi-stage approach:
1. **Data Preparation**: Processing and cleaning raw university documents
2. **Semantic Chunking**: Splitting documents into semantically coherent segments
3. **Deduplication**: Removing redundant content to improve training efficiency
4. **Topic Discovery**: Identifying latent topics using BERTopic with GPU acceleration
5. **Synthetic Data Generation**: Creating conversational QA pairs using RAFT methodology
6. **Fine-Tuning**: Training LLMs with selective layer unfreezing using Axolotl

## Project Structure

```
.
├── axolotl_training/          # Model fine-tuning configurations
│   ├── faullmmistralsmall8head.yml          # Stage 1: Continued pretraining config
│   └── faullmmistralsmall8head_instruct.yml # Stage 2: Instruction tuning config
│
├── batching/                  # Distributed batch inference system
│   ├── worker.py              # Async worker for parallel API requests
│   ├── inference.py           # Inference classes for various tasks
│   ├── worker_config.json     # Worker configuration
│   └── job.sh                 # HPC job submission script
│
├── bert/                      # Topic modeling with BERTopic
│   ├── script_bert.py         # BERTopic training with GPU-accelerated UMAP/HDBSCAN
│   ├── script_deoutlier_bert.py  # Outlier removal from topic assignments
│   ├── bert_topic.ipynb       # Interactive topic exploration
│   └── topics.txt             # Discovered topic labels
│
├── chunking/                  # Text segmentation utilities
│   ├── main.py                # vLLM-based chunking experiments
│   ├── chunk.ipynb            # Interactive chunking development
│   ├── QnA.ipynb              # Question-Answer pair generation
│   ├── quality.ipynb          # Chunk quality assessment
│   └── chunking_script/
│       └── chunking.py        # Chunking with tiktoken
│
├── dataprocessing/            # Data preparation and RAFT implementation
│   ├── raft_faiss_script.py   # FAISS index creation for dense retrieval
│   ├── popcontext.py          # RAG context population for conversations
│   ├── convo_dedup.ipynb      # Conversation deduplication
│   ├── oppose.ipynb           # Adversarial data augmentation
│   └── RAFT_dataset_setup.ipynb  # RAFT dataset construction
│
└── text-dataset-deduplication/  # Document-level deduplication
    ├── dedup_script.sh        # Deduplication pipeline orchestration
    ├── faumixer.py            # Attribute mixing for dedup filtering
    └── README.md              # Deduplication module documentation
```

## Modules

### Data Processing

The `dataprocessing/` module handles data preparation and implements the RAFT (Retrieval Augmented Fine-Tuning) methodology.

**Key Components:**
- **FAISS Index Creation** (`raft_faiss_script.py`): Builds dense vector indices using multilingual E5-large embeddings for efficient similarity search
- **Context Population** (`popcontext.py`): Implements RAG-style context injection into conversational training data
- **Dataset Construction** (`RAFT_dataset_setup.ipynb`): Orchestrates RAFT dataset creation with golden and distractor documents

**Technical Details:**
- Embedding Model: `intfloat/multilingual-e5-large`
- Index Type: FAISS IndexFlatL2
- Context Token Limit: 16,000 tokens per conversation

### Text Chunking

The `chunking/` module provides utilities for splitting documents into semantically coherent segments optimized for LLM processing.

**Features:**
- Recursive character-based splitting with tiktoken encoding
- Configurable chunk sizes (default: 600 tokens)
- Chunk overlap for context preservation (100 tokens)
- Metadata preservation (timestamps, file paths, chunk indices)

### Deduplication

The `text-dataset-deduplication/` module removes duplicate content using the Dolma toolkit with custom preprocessing scripts.

**Approach:**
- Paragraph-level duplicate detection using BFF (Bloom Filter Forest)
- Configurable deduplication threshold based on duplicate-to-length ratio
- Attribute-based filtering for fine-grained control


### Topic Modeling

The `bert/` module implements GPU-accelerated topic modeling using BERTopic with cuML backends.

**Configuration:**
- Embedding: `intfloat/multilingual-e5-large`
- Dimensionality Reduction: cuML UMAP (n_components=5, n_neighbors=15)
- Clustering: cuML HDBSCAN (min_samples=50)
- Representation: Maximal Marginal Relevance (diversity=0.5)
- TF-IDF: Class-based TF-IDF with frequent word reduction

**Output:**
- Topic assignments for each document
- Topic hierarchy and inter-topic distances
- Model serialization in safetensors format

### Batch Inference

The `batching/` module provides a high-throughput asynchronous inference system for synthetic data generation.

**Features:**
- Async request queue with configurable concurrency
- Automatic retry mechanism (up to 30 attempts)
- Multiple inference modes:
  - `QnAGenInference`: Question-Answer pair generation
  - `QualityScoreInference`: Markdown-to-text conversion
  - `OpposeConvoInference`: Adversarial conversation generation
  - `StructuralQnAInference`: Structured QA generation

**Architecture:**
- Concurrent requests: Configurable via `ON_THE_FLY_REQUESTS`
- Request timeout: 2 minutes
- Output format: JSONL with streaming writes

### Model Training

The `axolotl_training/` module contains configurations for two-stage fine-tuning using Axolotl.

**Stage 1: Continued Pretraining** (`faullmmistralsmall8head.yml`)
- Base Model: Mistral Small (8-head variant)
- Training Type: Completion-based pretraining
- Sequence Length: 4,096 tokens
- Sample Packing: Enabled

**Stage 2: Instruction Tuning** (`faullmmistralsmall8head_instruct.yml`)
- Base Model: Stage 1 output
- Training Type: Chat template with conversational data
- Sequence Length: 32,768 tokens
- Sample Packing: Enabled

**Selective Layer Unfreezing:**
Both stages employ selective unfreezing of transformer layers (layers 5, 11, 17, 23, 29, 35, 41, 47) including:
- Self-attention projections (Q, K, V, O)
- MLP layers (gate, up, down projections)
- Layer normalization weights
- Embedding and LM head weights

## Technical Requirements

### Core Dependencies

| Component | Requirements |
|-----------|--------------|
| Topic Modeling | `bertopic`, `cuml`, `sentence-transformers` |
| Chunking | `langchain-text-splitters`, `tiktoken` |
| Deduplication | `dolma` toolkit |
| Batch Inference | `openai`, `aiofiles`, `asyncio` |
| Training | `axolotl`, `transformers`, `torch` |
| Vector Search | `faiss-gpu`, `sentence-transformers` |
