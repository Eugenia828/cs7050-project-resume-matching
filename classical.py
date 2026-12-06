"""Data preparation and the two classical methods (CPU, about a minute).

1. Join jobs, resumes and labels; split 70/15/15 by job so test jobs are unseen.   -> pairs.jsonl
2. Method 1: TF-IDF cosine similarity between job and resume.                      -> results_tfidf.json
3. Method 2: TF-IDF features + logistic regression.                                 -> results_logreg.json
4. Check: can the label be predicted from the resume alone, or the job alone?       -> results_ablation.json
"""
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

FIELDS = ["about_me", "work_experience", "education", "skills", "projects", "certificates", "languages", "other"]
HEDGES = ["limited", "though", "although", "rather than", "not ", "basic", "exposure", "modest", "minimal", "however", "while my"]


def flatten(v):
    """Turn a nested resume field (list / dict / text) into one line of text."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(flatten(x) for x in v if flatten(x))
    if isinstance(v, dict):
        return "; ".join(f"{k}: {flatten(x)}" for k, x in v.items() if flatten(x))
    return str(v).strip()


def load_pairs():
    jobs = pd.DataFrame(json.load(open("data/jobs.json")))
    resumes = pd.DataFrame(json.load(open("data/resumes.json")))
    labels = pd.DataFrame(json.load(open("data/job_resume_mapping.json")))
    resumes["resume"] = resumes.apply(lambda r: "\n".join(
        f"{f.replace('_', ' ').title()}: {flatten(r.get(f))}" for f in FIELDS if flatten(r.get(f))), axis=1)
    jobs["job"] = jobs.job_title + "\n" + jobs.text
    df = (labels.merge(jobs[["job_id", "job_title", "role_level", "job"]], on="job_id")
                .merge(resumes[["cv_id", "resume"]], on="cv_id"))
    # grouped split: 70% train, then the rest halved into validation and test
    train_idx, rest_idx = next(GroupShuffleSplit(1, test_size=0.30, random_state=42).split(df, groups=df.job_id))
    rest = df.iloc[rest_idx]
    val_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.50, random_state=42).split(rest, groups=rest.job_id))
    df["split"] = "train"
    df.loc[rest.index[val_idx], "split"] = "val"
    df.loc[rest.index[test_idx], "split"] = "test"
    return df


def metrics(y, pred, score=None):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    m = dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f1, confusion=confusion_matrix(y, pred).tolist())
    if score is not None:
        m["roc_auc"] = roc_auc_score(y, score)
    return {k: round(float(v), 4) if not isinstance(v, list) else v for k, v in m.items()}


df = load_pairs()
df.to_json("pairs.jsonl", orient="records", lines=True)
train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
print(df.groupby("split").agg(pairs=("is_good_fit", "size"), good_fit=("is_good_fit", "mean"), jobs=("job_id", "nunique")))

# ---- Method 1: TF-IDF cosine similarity, threshold chosen for F1 on validation ----
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
vec.fit(pd.concat([train.job.drop_duplicates(), train.resume]))
df["tfidf_sim"] = np.asarray(vec.transform(df.job).multiply(vec.transform(df.resume)).sum(1)).ravel()
val, test = df[df.split == "val"], df[df.split == "test"]
grid = np.quantile(val.tfidf_sim, np.linspace(0.05, 0.95, 91))
t = grid[np.argmax([metrics(val.is_good_fit, val.tfidf_sim >= g)["f1"] for g in grid])]
res = dict(method="TF-IDF cosine", threshold=round(float(t), 4), test=metrics(test.is_good_fit, test.tfidf_sim >= t, test.tfidf_sim))
json.dump(res, open("results_tfidf.json", "w"), indent=1)
df[["job_id", "cv_id", "split", "is_good_fit", "tfidf_sim"]].to_csv("tfidf_scores.csv", index=False)
print("TF-IDF cosine:", res["test"])

# ---- Method 2: TF-IDF features + logistic regression (C chosen on validation) ----
vec2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
vec2.fit(pd.concat([train.job.drop_duplicates(), train.resume]))
train = df[df.split == "train"]


def features(d):
    J, R = vec2.transform(d.job), vec2.transform(d.resume)
    return hstack([R, J.multiply(R), csr_matrix(d.tfidf_sim.values[:, None])]).tocsr()


best = max((LogisticRegression(C=C, max_iter=3000).fit(features(train), train.is_good_fit) for C in [0.3, 1, 3, 10, 30]),
           key=lambda m: metrics(val.is_good_fit, m.predict(features(val)))["f1"])
names = np.array(["resume:" + w for w in vec2.get_feature_names_out()] + ["job*resume:" + w for w in vec2.get_feature_names_out()] + ["cosine"])
order = np.argsort(best.coef_[0])
res = dict(method="TF-IDF + Logistic Regression", C=best.C,
           test=metrics(test.is_good_fit, best.predict(features(test)), best.predict_proba(features(test))[:, 1]),
           top_neg_features=names[order[:15]].tolist(), top_pos_features=names[order[-15:]][::-1].tolist())
json.dump(res, open("results_logreg.json", "w"), indent=1)
print("TF-IDF + LogReg:", res["test"])

# ---- Check: resume-only vs job-only classifiers, and hedging words ----
out = {}
for name, col in [("resume_only", "resume"), ("job_only", "job")]:
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(train[col])
    m = LogisticRegression(C=3, max_iter=3000).fit(v.transform(train[col]), train.is_good_fit)
    out[name] = metrics(test.is_good_fit, m.predict(v.transform(test[col])))
df["hedges"] = sum(df.resume.str.lower().str.count(h) for h in HEDGES)
out["mean_hedge_terms_per_resume"] = df.groupby("is_good_fit").hedges.mean().round(2).to_dict()
json.dump(out, open("results_ablation.json", "w"), indent=1)
print("Resume only:", out["resume_only"], "| Job only:", out["job_only"], "| Hedges:", out["mean_hedge_terms_per_resume"])
