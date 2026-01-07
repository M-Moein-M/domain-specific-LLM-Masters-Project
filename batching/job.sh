#!/bin/bash -l
#
#SBATCH --ntasks=1
#SBATCH --time=00:20:00
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV             # enable export of environment from this script to srun
cd /home/hpc/b216dc/b216dc18/faullm/batching
source batchenv/bin/activate

python worker.py --input-files /home/hpc/b216dc/b216dc18/faullm/batching/dataset/sample.jsonl --output-file /home/hpc/b216dc/b216dc18/faullm/batching/merged/output.jsonl > /home/hpc/b216dc/b216dc18/faullm/batching/log.log
