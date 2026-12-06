#!/usr/bin/env bash
# Reproduces every result. Run on an NRP JupyterHub server with a 24 GB GPU:  bash run_all.sh YOUR_NETID
set -euo pipefail
NETID="${1:?usage: bash run_all.sh YOUR_NETID}"
pip install -q -r requirements.txt
export USE_HUB_KERNELS=NO

python classical.py                                   # data prep + methods 1 and 2 (CPU, ~1 min)
python prompt_llm.py --netid "$NETID" --shots 3       # method 3: prompted Qwen, zero-shot and 3-shot
python lora_llm.py   --netid "$NETID"                 # method 4: LoRA, main configuration
python lora_llm.py   --netid "$NETID" --target_modules q_proj,k_proj,v_proj,o_proj --out results_lora_attn.json --save_dir ad_attn
python lora_llm.py   --netid "$NETID" --rank 4  --out results_lora_r4.json  --save_dir ad_r4
python lora_llm.py   --netid "$NETID" --rank 64 --out results_lora_r64.json --save_dir ad_r64
python figures.py                                     # results_table.md + figures 1-8
