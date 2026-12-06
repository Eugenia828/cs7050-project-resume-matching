"""Shared helpers for the Qwen2.5 prompting and LoRA experiments."""
import json, time, sys, contextlib, torch, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

SYSTEM = ("You are an experienced technical recruiter. Decide whether the candidate is a good fit for the job. "
          "Pay attention to required skills, years of experience and seniority, and to any gaps the candidate admits. "
          "Answer with exactly one word: Yes or No.")

def _cut(t, n, tok):
    ids = tok.encode(t, add_special_tokens=False)
    return t if len(ids) <= n else tok.decode(ids[:n])

def user_turn(job, resume, tok, max_resume_tokens=900, max_job_tokens=500):
    return {"role": "user", "content": f"JOB POSTING:\n{_cut(job, max_job_tokens, tok)}\n\nRESUME:\n{_cut(resume, max_resume_tokens, tok)}"
            "\n\nIs this candidate a good fit for the job? Answer Yes or No."}

def build_messages(job, resume, tok, shots=None):
    """shots: optional list of (job, resume, label) solved examples placed before the real question (few-shot)."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for sj, sr, sl in (shots or []):
        msgs += [user_turn(sj, sr, tok, 450, 300), {"role": "assistant", "content": "Yes" if sl else "No"}]
    return msgs + [user_turn(job, resume, tok)]

def prompt_text(job, resume, tok, shots=None):
    return tok.apply_chat_template(build_messages(job, resume, tok, shots), tokenize=False, add_generation_prompt=True)

def pick_shots(train_df, k, seed=0):
    """k solved training examples, alternating good / not-good fit, from different jobs."""
    if not k: return []
    pos = train_df[train_df.is_good_fit == 1].drop_duplicates("job_id").sample(frac=1, random_state=seed)
    neg = train_df[train_df.is_good_fit == 0].drop_duplicates("job_id").sample(frac=1, random_state=seed + 1)
    rows = [(pos if i % 2 == 0 else neg).iloc[i // 2] for i in range(k)]
    return [(r.job, r.resume, int(r.is_good_fit)) for r in rows]

def receipt(label, netid, notes=""):
    """Wrap GPU work in the course's cs7050_receipt.record_run (looked up next to this file and one folder up).
    With no --netid (local testing only) the run is NOT logged and a warning is printed."""
    if not netid:
        print("\n!! No --netid given: this run will NOT produce a course receipt (fine for local tests only).\n", file=sys.stderr)
        return contextlib.nullcontext()
    if not torch.cuda.is_available():
        sys.exit("!! CUDA/GPU not available to PyTorch, refusing to start a receipted run on CPU. "
                 "Stop your server and start it again with a GPU profile.")
    here = Path(__file__).resolve().parent
    for p in (here, here.parent): sys.path.insert(0, str(p))
    from cs7050_receipt import record_run  # fails loudly if the course file is missing
    return record_run(label, netid=netid, notes=notes)

def yes_no_ids(tok):
    y = tok.encode("Yes", add_special_tokens=False); n = tok.encode("No", add_special_tokens=False)
    return y[0], n[0]

@torch.no_grad()
def score(model, tok, df, batch_size=8, desc="", shots=None):
    """Return P(Yes) / (P(Yes)+P(No)) for the first answer token, per pair."""
    model.eval(); yid, nid = yes_no_ids(tok); tok.padding_side = "left"
    texts = [prompt_text(j, r, tok, shots) for j, r in zip(df.job, df.resume)]
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i+batch_size], return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        out.extend(torch.softmax(logits[:, [yid, nid]], -1)[:, 0].cpu().tolist())
        if (i // batch_size) % 10 == 0: print(f"{desc} {i+len(enc['input_ids'])}/{len(texts)}", flush=True)
    return np.array(out)

def metrics(y, p_yes, threshold=0.5):
    pred = (p_yes >= threshold).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    m = dict(threshold=round(float(threshold), 4), accuracy=accuracy_score(y, pred), precision=pr, recall=rc, f1=f1,
             confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())
    try: m["roc_auc"] = roc_auc_score(y, p_yes)
    except ValueError: pass
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}

def tune_threshold(y, p):
    grid = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return float(max(grid, key=lambda t: metrics(y, p, t)["f1"]))

def gpu_info():
    if not torch.cuda.is_available(): return {"device": "cpu"}
    return {"device": torch.cuda.get_device_name(0), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}

def load_splits(path="pairs.jsonl", limit=None, seed=0):
    df = pd.read_json(path, lines=True)
    sp = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if limit:
        sp = {s: d.sample(min(limit, len(d)), random_state=seed).reset_index(drop=True) for s, d in sp.items()}
    return sp
