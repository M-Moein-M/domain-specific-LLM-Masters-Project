"""
This script processes JSONL files containing text data and splits the text into smaller chunks.
Each chunk is then written to new JSONL files with metadata and chunk numbers.

Usage:
    python chunking.py --input_files <input_files> --output_prefix <output_file_prefix> --max_file_size <max_file_size>

Arguments:
    --input_files: The JSONL files to process, separated by commas.
    --output_prefix: The prefix for the output JSONL files. Default is "chunks".
    --max_file_size: The maximum size (in bytes) for each output JSONL file. Default is 4 GB (4 * 1024 * 1024 * 1024 bytes).

Example:
    python chunking.py --input_files file1.jsonl,file2.jsonl --output_prefix my_chunks --chunk_size 600 --max_file_size 4294967296

This will process the specified JSONL files and write the output to JSONL files with the prefix "my_chunks".
Each JSONL file will be up to 4 GB in size.
"""

import json
import os
from tqdm import tqdm
import argparse
import uuid
import tiktoken
import time
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

MAX_SIZE = 4 * 1024 * 1024 * 1024
enc = tiktoken.get_encoding("cl100k_base")

def write_jsonl_file(data, file_index):
    """Write a list of data to a JSONL file."""
    output_file = f"{OUTPUT_FILE_PREFIX}_{file_index}.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record) + "\n")

    print(f"Written {len(data)} records to {output_file}")

def chunk_text(text, chunk_size=1024):
    """Chunk the text into smaller pieces."""
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk text data in JSONL files.")
    parser.add_argument("--input_files", type=str, required=True, help="JSONL files to process, separated by commas.")
    parser.add_argument("--output_prefix", type=str, default="chunks", help="Prefix for the output JSONL files.")
    parser.add_argument("--chunk_size", type=int, default=600, help="Maximum size (in bytes) for each output JSONL file.")
    parser.add_argument("--max_file_size", type=int, default=MAX_SIZE, help="Maximum size (in bytes) for each output JSONL file.")

    args = parser.parse_args()

    input_files = args.input_files.split(',')
    chunk_size = args.chunk_size
    output_size = 0
    file_index = 1
    current_size = 0
    current_batch = []

    # text_splitter = CharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=chunk_size, chunk_overlap=100)
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=chunk_size, chunk_overlap=100)

    for file in input_files:
        with open(file, 'r', encoding='utf-8') as inputf:
            progress_bar = tqdm(total=400_000)
            for line in inputf:
                progress_bar.update(1)
                record = json.loads(line)
                text = record["text"]
                chunks = text_splitter.split_text(text)
                for i, chunk in enumerate(chunks):
                    obj = {
                        "id": str(uuid.uuid4()),
                        "fk": record["id"],
                        "text": chunk,
                        "chunk_no": i,
                        "timestamp": record['timestamp'],
                        "chunk_date": int(time.time()),
                        "file_path": record['file_path'],
                        "tokens": len(enc.encode(chunk))
                    }
                    obj_size = len(json.dumps(obj).encode("utf-8"))
                    if current_size + obj_size > MAX_SIZE:
                        with open(f'{args.output_prefix}_{file_index}.jsonl', 'w') as f:
                            for line in current_batch:
                                f.write(json.dumps(line) + '\n')

                        current_batch = []
                        current_size = 0
                        file_index += 1

                    current_batch.append(obj)
                    current_size += obj_size

    # Write any remaining records
    if current_batch:
        with open(f'{args.output_prefix}_{file_index}.jsonl', 'w', encoding='utf-8') as f:
            for line in current_batch:
                f.write(json.dumps(line) + '\n')