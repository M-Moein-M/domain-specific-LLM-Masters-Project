# generate carnage.sh
import json

endpoints = [
"10.28.53.148",
"10.28.53.148",
"10.28.53.148",
"10.28.53.148",
"10.28.53.148",

]
agent = "generate"
input_folder = "/home/hpc/b216dc/b216dc18/faullm/vllm/chunking_script/chunks4096/deduplicated"
output_folder = "/home/hpc/b216dc/b216dc18/faullm/vllm/chunking_script/chunks4096/convo"
model = "/anvme/workspace/unrz103h-helma/base_models/full"
log_folder = f"{output_folder}/logs"
# model = "mistralai/Mixtral-8x7B-Instruct-v0.1"
start_index=181
with open("carnage.sh", "w") as f:
    worker_config = dict()
    f.write("#!/bin/bash""\n")
    f.write(f"mkdir -p {log_folder}""\n")
    f.write(f"mkdir -p {output_folder}""\n")
    for i, endpoint in enumerate(endpoints):
        k = i + start_index
        worker_id = f'WORKER_{k}'
        f.write(f"python worker.py --worker-id {worker_id} --input-files {input_folder}/x{k:03}_split.jsonl --output-file {output_folder}/output_{k:03}.jsonl --model {model} --agent {agent} --endpoint {endpoint} --max-concurrent 20  &>  {log_folder}/out_{k:03}.log &""\n")
        worker_config[worker_id] = {"endpoint" : endpoint}
    f.write("echo CARNAGE STARTED""\n")
    f.write("date""\n")
    
with open("worker_config.json", "r")as f:
    cfg = json.load(f)
    cfg.update(worker_config)
with open("worker_config.json", "w")as f:
    json.dump(cfg, f, indent=2)