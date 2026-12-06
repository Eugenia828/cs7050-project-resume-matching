"""Live demo: load the trained LoRA adapter and score a few test pairs it never saw.
    python demo_predict.py                 # 2 good-fit + 2 bad-fit test pairs
    python demo_predict.py --n 3 --base    # also show the un-tuned (prompted) model's score
Works on any GPU, or on CPU (slower). Not a training run, so no receipt is needed."""
import argparse, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from llm_common import score
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--adapter", default="lora_adapter")
ap.add_argument("--n", type=int, default=2, help="pairs of each label")
ap.add_argument("--base", action="store_true", help="also score with the un-tuned model")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
df = pd.read_json("pairs.jsonl", lines=True)
te = df[df.split == "test"]
pick = pd.concat([te[te.is_good_fit == 1].sample(a.n, random_state=a.seed), te[te.is_good_fit == 0].sample(a.n, random_state=a.seed)]).reset_index(drop=True)
tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev)
p_base = score(model, tok, pick, batch_size=1) if a.base else None
model = PeftModel.from_pretrained(model, a.adapter).to(dev)
p_lora = score(model, tok, pick, batch_size=1)
for i, r in pick.iterrows():
    print("=" * 78)
    print(f"JOB: {r.job_title}  ({r.role_level})")
    print("RESUME (start):", r.resume[:300].replace("\n", " | "), "...")
    line = f"TRUE LABEL: {'GOOD FIT' if r.is_good_fit else 'NOT A FIT'}   |   LoRA P(Yes) = {p_lora[i]:.3f} -> {'GOOD FIT' if p_lora[i] >= 0.5 else 'NOT A FIT'}"
    if p_base is not None: line += f"   |   un-tuned P(Yes) = {p_base[i]:.3f}"
    print(line)
print("=" * 78)
