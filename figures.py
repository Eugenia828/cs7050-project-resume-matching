"""Results table and the report's eight figures, from the saved results (run after the experiments).
-> results_table.md, figure1_*.png ... figure8_*.png (numbered as in the report)"""
import json, glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#1baa8e", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
def title(ax, t): ax.set_title(t, loc="left", fontsize=11, color=INK)

# ---- results table ----
order = ["results_tfidf.json", "results_logreg.json", "results_prompt.json"] + sorted(glob.glob("results_prompt_*-shot.json")) \
      + ["results_lora.json"] + sorted(f for f in glob.glob("results_lora_*.json"))
rows = ["| Method / config | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion [[TN,FP],[FN,TP]] | Train s | Infer s/pair |",
        "|---|---|---|---|---|---|---|---|---|"]
for f in order:
    try: r = json.load(open(f))
    except FileNotFoundError: continue
    t = r["test"]; name = r.get("label") or r["method"]
    rows.append(f"| {name} | {t['accuracy']} | {t['precision']} | {t['recall']} | {t['f1']} | {t.get('roc_auc','')} | {t['confusion']} | {r.get('train_seconds','–')} | {r.get('seconds_per_pair','–')} |")
open("results_table.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))

# ---- figures 1 and 6 ----
df = pd.read_json("pairs.jsonl", lines=True).merge(pd.read_csv("tfidf_scores.csv")[["job_id","cv_id","tfidf_sim"]])
# Fig 1: cosine distribution by label
fig, ax = plt.subplots(figsize=(6.5, 3.2))
bins = np.linspace(0, 0.4, 41)
for lab, c, name in [(1, BLUE, "Good fit"), (0, ORANGE, "Not a good fit")]:
    ax.hist(df[df.is_good_fit==lab].tfidf_sim, bins=bins, histtype="step", linewidth=2, color=c, label=name)
ax.set_xlabel("TF-IDF cosine similarity (job vs. resume)"); ax.set_ylabel("Pairs")
ax.legend(frameon=False); ax.set_title("Bad-fit resumes overlap the job's wording more than good-fit ones", loc="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig("figure6_tfidf_by_label.png", dpi=200)
# Fig 2: test F1 / accuracy by method
rows = []
for f in ["results_tfidf.json", "results_logreg.json", "results_prompt.json", "results_lora.json"]:
    if os.path.exists(f):
        r = json.load(open(f)); rows.append((r["method"].replace(" (zero-shot)", "").replace("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B").split(" (r=")[0], r["test"]["accuracy"], r["test"]["f1"]))
fig, ax = plt.subplots(figsize=(6.5, 0.6 + 0.55*len(rows)))
y = np.arange(len(rows)); h = 0.36
ax.barh(y - h/2 - 0.01, [r[1] for r in rows], h, color=BLUE, label="Accuracy")
ax.barh(y + h/2 + 0.01, [r[2] for r in rows], h, color=ORANGE, label="F1")
for i, r in enumerate(rows):
    ax.text(r[1] + 0.01, i - h/2, f"{r[1]:.3f}", va="center", fontsize=8, color=INK); ax.text(r[2] + 0.01, i + h/2, f"{r[2]:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 1.1); ax.axvline(0.5, color=MUTED, lw=1, ls="--")
ax.set_xlabel("Test set score (dashed line = chance accuracy)"); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
fig.tight_layout(); fig.savefig("figure1_method_comparison.png", dpi=200)

# ---- figures 2-5, 7, 8 ----
pairs = pd.read_json("pairs.jsonl", lines=True)
HEDGE = ["limited","though","although","rather than","not ","basic","exposure","modest","minimal","however","while my"]
pairs["hedges"] = sum(pairs.resume.str.lower().str.count(h) for h in HEDGE)
def scores(csv): return pd.read_csv(csv).merge(pairs[["job_id","cv_id","role_level","hedges"]], on=["job_id","cv_id"])
lora, zs, fs = scores("results_lora_test_scores.csv"), scores("results_prompt_zero-shot_test_scores.csv"), scores("results_prompt_3-shot_test_scores.csv")
tf = pd.read_csv("tfidf_scores.csv").query("split == 'test'")

# Fig 3: ROC curves
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for name, y, s, c, ls in [("LoRA Qwen2.5-1.5B", lora.is_good_fit, lora.p_yes, BLUE, "-"), ("Prompted, 3-shot", fs.is_good_fit, fs.p_yes, AQUA, "-"),
                          ("Prompted, zero-shot", zs.is_good_fit, zs.p_yes, AQUA, "--"), ("TF-IDF cosine", tf.is_good_fit, tf.tfidf_sim, ORANGE, "-")]:
    f, t, _ = roc_curve(y, s); ax.plot(f, t, color=c, ls=ls, lw=2, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_aspect("equal")
ax.legend(frameon=False, loc="lower right", fontsize=8.5); title(ax, "ROC curves on the test set")
fig.tight_layout(); fig.savefig("figure2_roc_curves.png", dpi=200)

# Fig 4: P(Yes) distributions, prompted vs LoRA
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
bins = np.linspace(0, 1, 26)
for ax, d, name in [(axes[0], zs, "Prompted, zero-shot"), (axes[1], lora, "LoRA fine-tuned")]:
    for lab, c, n in [(1, BLUE, "Good fit"), (0, ORANGE, "Not a good fit")]:
        ax.hist(d[d.is_good_fit == lab].p_yes, bins=bins, histtype="step", lw=2, color=c, label=n)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--"); ax.set_xlabel("Model's P(Yes)"); title(ax, name)
axes[0].set_ylabel("Test pairs (log scale)"); axes[0].set_yscale("log"); axes[1].legend(frameon=False, loc="upper center")
fig.suptitle("The prompted model says Yes to almost everyone; LoRA separates the two groups", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig("figure3_confidence.png", dpi=200)

# Fig 5: accuracy by seniority level
thr = {"lora": json.load(open("results_lora.json"))["test"]["threshold"], "fs": json.load(open("results_prompt_3-shot.json"))["test"]["threshold"]}
levels = ["Junior level", "Mid level", "Senior level"]
acc = {k: [((d.p_yes >= thr[k]).astype(int) == d.is_good_fit)[d.role_level == l].mean() for l in levels] for k, d in [("lora", lora), ("fs", fs)]}
fig, ax = plt.subplots(figsize=(6.2, 3.4)); x = np.arange(3); w = 0.36
for off, k, c, n in [(-w/2 - 0.01, "lora", BLUE, "LoRA fine-tuned"), (w/2 + 0.01, "fs", AQUA, "Prompted, 3-shot")]:
    ax.bar(x + off, acc[k], w, color=c, label=n)
    for xi, v in zip(x + off, acc[k]): ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, [l.replace(" level", "") for l in levels]); ax.set_ylim(0.5, 1.05); ax.set_ylabel("Test accuracy")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2); ax.set_title("Both LLMs are weakest on senior-level jobs", loc="left", fontsize=11, color=INK, pad=26)
fig.tight_layout(); fig.savefig("figure7_accuracy_by_seniority.png", dpi=200)

# Fig 6: LoRA sweep
runs = []
for f in sorted(glob.glob("results_lora*.json")):
    r = json.load(open(f)); h = r["hyperparams"]
    nm = ("Attention only" if h["target_modules"].count(",") == 3 else f"Rank {h['rank']}") if f != "results_lora.json" else "Main (rank 16)"
    if h.get("train_n", 2772) != 2772: nm = f"{h['train_n']} training pairs"
    if h["lr"] != 2e-4: nm = f"lr {h['lr']:g}"
    runs.append((nm, r["trainable_params"] / 1e6, r["test"]["accuracy"], r["test"]["roc_auc"], r["train_seconds"] / 60))
runs.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(6.2, 3.4))
y = np.arange(len(runs))
ax.barh(y, [r[2] for r in runs], 0.55, color=BLUE)
for i, r in enumerate(runs): ax.text(r[2] + 0.002, i, f"{r[2]:.3f}  ·  {r[1]:.1f} M params  ·  {r[4]:.0f} min", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [r[0] for r in runs]); ax.set_xlim(0.90, 1.0); ax.set_xlabel("Test accuracy (axis starts at 0.90)")
title(ax, "LoRA settings all land within one point of each other")
fig.tight_layout(); fig.savefig("figure4_lora_sweep.png", dpi=200)

# Fig 7: training loss
log = pd.DataFrame(json.load(open("results_lora.json"))["loss_log"])
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(log.step, log.loss, color=GRID, lw=1, label="Per step")
ax.plot(log.step, log.loss.rolling(10, min_periods=1).median(), color=BLUE, lw=2, label="Rolling median (10 steps)")
ax.axvline(log[log.epoch == 1].step.min(), color=MUTED, ls="--", lw=1); ax.text(log[log.epoch == 1].step.min() + 3, ax.get_ylim()[1] * 0.85, "epoch 2", color=MUTED, fontsize=8)
ax.set_yscale("log"); ax.set_xlabel("Optimizer step"); ax.set_ylabel("Answer-token loss (log scale)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2); ax.set_title("Main LoRA run learns the task within about 20 steps", loc="left", fontsize=11, color=INK, pad=26)
fig.tight_layout(); fig.savefig("figure5_training_loss.png", dpi=200)

# Fig 8: hedging evidence
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
bins = np.arange(0, 21) - 0.5
for lab, c, n in [(1, BLUE, "Good fit"), (0, ORANGE, "Not a good fit")]:
    axes[0].hist(pairs[pairs.is_good_fit == lab].hedges.clip(upper=19), bins=bins, histtype="step", lw=2, color=c, label=n)
axes[0].set_xlabel("Hedge terms in the resume (19 = 19+)"); axes[0].set_ylabel("Resumes"); axes[0].legend(frameon=False); title(axes[0], "All 3,962 pairs")
bad = lora[lora.is_good_fit == 0]; pred = (bad.p_yes >= thr["lora"])
vals = [bad[~pred].hedges.mean(), bad[pred].hedges.mean()]
axes[1].bar([0, 1], vals, 0.5, color=[MUTED, ORANGE])
for i, v in enumerate(vals): axes[1].text(i, v + 0.15, f"{v:.1f}", ha="center", color=INK)
axes[1].set_xticks([0, 1], [f"Rejected (correct)\nn = {(~pred).sum()}", f"Accepted (error)\nn = {pred.sum()}"])
axes[1].set_ylabel("Mean hedge terms"); axes[1].set_ylim(0, max(vals) * 1.2); title(axes[1], "Bad-fit resumes, by LoRA's decision")
fig.suptitle("Bad fits hedge; the ones LoRA wrongly accepts barely do", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig("figure8_hedging.png", dpi=200)
print("wrote results_table.md and figure1-figure8")
