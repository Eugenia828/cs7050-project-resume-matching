"""Method 3: LoRA fine-tuning of Qwen2.5-1.5B-Instruct on labelled job-resume pairs.
Loss is computed only on the one-word answer token (Yes/No); evaluation uses the same P(Yes) scoring as prompt_llm.py."""
import argparse, json, time, math, random, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
import copy
from llm_common import load_splits, prompt_text, score, metrics, tune_threshold, gpu_info, receipt
ap = argparse.ArgumentParser()
ap.add_argument("--netid", default=None, help="your KSU NetID (required for a course receipt)")
ap.add_argument("--alpha", type=int, default=None, help="default 2*rank")
ap.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--train_n", type=int, default=None, help="subsample training pairs (learning curve)")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch_size", type=int, default=4)
ap.add_argument("--grad_accum", type=int, default=4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default="results_lora.json")
ap.add_argument("--save_dir", default="lora_adapter")
a = ap.parse_args()
a.alpha = a.alpha or 2 * a.rank
def train_and_eval(a, label):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(dev)
    if dev == "cuda": model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=a.target_modules.split(",")))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad); total = sum(p.numel() for p in model.parameters())
    model.print_trainable_parameters()
    sp = load_splits(limit=a.limit)
    if a.train_n: sp["train"] = sp["train"].sample(min(a.train_n, len(sp["train"])), random_state=0).reset_index(drop=True)

    def encode(row):
        p = tok(prompt_text(row.job, row.resume, tok), add_special_tokens=False)["input_ids"]
        ans = tok("Yes" if row.is_good_fit else "No", add_special_tokens=False)["input_ids"][:1]
        return p + ans, [-100] * len(p) + ans
    train = [encode(r) for r in sp["train"].itertuples()]

    def collate(b):
        L = max(len(x) for x, _ in b); pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(x)) + x for x, _ in b]); lab = torch.tensor([[-100] * (L - len(y)) + y for _, y in b])
        att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x, _ in b])
        return ids.to(dev), att.to(dev), lab.to(dev)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / (a.batch_size * a.grad_accum)) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    log, best = [], (-1, None)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); random.shuffle(train); run = 0.0
        for i in range(0, len(train), a.batch_size):
            ids, att, lab = collate(train[i:i + a.batch_size])
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / a.grad_accum
            loss.backward(); run += loss.item()
            if (i // a.batch_size + 1) % a.grad_accum == 0 or i + a.batch_size >= len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
                log.append(dict(epoch=ep, step=len(log) + 1, loss=round(run, 4))); run = 0.0
                if len(log) % 10 == 0: print(log[-1], flush=True)
        pv = score(model, tok, sp["val"], a.batch_size * 2, f"val ep{ep}")
        vm = metrics(sp["val"].is_good_fit.values, pv, 0.5); print("val", ep, vm, flush=True)
        if vm["f1"] > best[0]:
            best = (vm["f1"], ep); model.save_pretrained(a.save_dir); best_pv = pv
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()})
    train_secs = time.time() - t0
    if best[1] != a.epochs - 1:
        set_peft_model_state_dict(model, best_state)  # restore best-epoch adapter
    t1 = time.time(); pt = score(model, tok, sp["test"], a.batch_size * 2, "test"); inf = time.time() - t1
    t = tune_threshold(sp["val"].is_good_fit.values, best_pv)
    res = dict(method=f"LoRA fine-tuned Qwen2.5-1.5B-Instruct (r={a.rank})", label=label, model=a.model, best_epoch=best[1],
               hyperparams=dict(epochs=a.epochs, lr=a.lr, batch=a.batch_size * a.grad_accum, rank=a.rank, alpha=a.alpha, target_modules=a.target_modules, train_n=len(sp["train"])),
               trainable_params=trainable, total_params=total, trainable_pct=round(100 * trainable / total, 3),
               test_default_threshold=metrics(sp["test"].is_good_fit.values, pt, 0.5),
               test=metrics(sp["test"].is_good_fit.values, pt, t),
               train_seconds=round(train_secs, 1), inference_seconds=round(inf, 1), seconds_per_pair=round(inf / len(pt), 4),
               loss_log=log, **gpu_info())
    print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=1)); json.dump(res, open(a.out, "w"), indent=1)
    sp["test"].assign(p_yes=pt)[["job_id", "cv_id", "is_good_fit", "p_yes"]].to_csv(a.out.replace(".json", "_test_scores.csv"), index=False)

attn_only = a.target_modules == "q_proj,k_proj,v_proj,o_proj"
label = f"lora-r{a.rank}-{'attn' if attn_only else 'attnmlp'}-lr{a.lr:g}-n{a.train_n or 'all'}-{a.epochs}ep"
with receipt(label, a.netid, notes=f"resume matching; alpha={a.alpha} targets={a.target_modules} train_n={a.train_n} limit={a.limit}"):
    train_and_eval(a, label)
