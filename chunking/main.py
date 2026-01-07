from vllm import LLM, SamplingParams
import time
import pathlib
import tiktoken
from tqdm.auto import tqdm
from langchain.text_splitter import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter
import json
import numpy as np

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

sampling_params = SamplingParams( temperature=0.0, logprobs=1)

llm = LLM(model="AMead10/Llama-3.2-3B-Instruct-AWQ")
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
