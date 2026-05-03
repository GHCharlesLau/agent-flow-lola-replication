#!/bin/bash
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -p a100
#SBATCH --gpus-per-task=a100
#SBATCH --time=02:00:00
#SBATCH -o logs/finetune_%j.out
#SBATCH -e logs/finetune_%j.err

module load cuda/12.1

export N1N_API_KEY="$1"
export HF_TOKEN="$2"

cd /home/users/s1155227960/projects/AIBusiness/agent-flow-lola-replication/lola_replication
conda run -n env-lola python -u code/03_pure_llm_finetune.py
