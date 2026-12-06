"""Method 2: prompted Qwen2.5-1.5B-Instruct (no training), zero-shot and k-shot. Scores P(Yes) on val + test.
    python prompt_llm.py --netid YOURNETID --shots 3
"""
import argparse, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from llm_common import load_splits, score, metrics, tune_threshold, gpu_info, pick_shots, receipt
ap = argparse.ArgumentParser()
ap.add_argument("--netid", default=None, help="your KSU NetID (required for a course receipt)")
ap.add_argument("--shots", type=int, default=3, help="also run k-shot; 0 = zero-shot only")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--limit", type=int, default=None, help="subsample each split (for quick tests)")
ap.add_argument("--out", default="results_prompt.json")
a = ap.parse_args()
def run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev)
    sp = load_splits(limit=a.limit)
    y_val, y_test = sp["val"].is_good_fit.values, sp["test"].is_good_fit.values
    out = {}
    variants = [("zero-shot", [])] + ([(f"{a.shots}-shot", pick_shots(sp["train"], a.shots))] if a.shots else [])
    for name, shots in variants:
        bs = a.batch_size if not shots else max(1, a.batch_size // 4)  # few-shot prompts are ~3x longer
        t0 = time.time()
        pv = score(model, tok, sp["val"], bs, f"{name} val", shots); pt = score(model, tok, sp["test"], bs, f"{name} test", shots)
        secs = time.time() - t0
        t = tune_threshold(y_val, pv)
        out[name] = dict(method=f"Prompted Qwen2.5-1.5B-Instruct ({name})", model=a.model, shots=len(shots),
                         test_default_threshold=metrics(y_test, pt, 0.5), test=metrics(y_test, pt, t),
                         inference_seconds=round(secs, 1), pairs_scored=len(pv) + len(pt),
                         seconds_per_pair=round(secs / (len(pv) + len(pt)), 4), train_seconds=0, **gpu_info())
        sp["test"].assign(p_yes=pt)[["job_id", "cv_id", "is_good_fit", "p_yes"]].to_csv(a.out.replace(".json", f"_{name}_test_scores.csv"), index=False)
    return out

with receipt("resume-prompting", a.netid, notes=f"{a.model} shots=0,{a.shots} limit={a.limit}"):
    out = run(a)
print(json.dumps({k: {kk: v[kk] for kk in ("test", "seconds_per_pair")} for k, v in out.items()}, indent=1))
json.dump(out["zero-shot"], open(a.out, "w"), indent=1)
for name, r in out.items():
    if name != "zero-shot": json.dump(r, open(a.out.replace(".json", f"_{name}.json"), "w"), indent=1)
