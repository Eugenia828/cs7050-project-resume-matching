# Comparing Traditional Text Similarity, Prompting, and LoRA Fine-Tuning for Resume–Job Description Matching

CS 7050 term project, Eugenia Akurang (Section 01, Fall 2026).

Compares four ways to decide whether a resume fits a job, on the Multiview Job–Resume Matching dataset
(https://github.com/helenaceovic/Multiview-Job-Resume-Matching-with-Contrastive-Learning).

## Files

| File | What it does |
|---|---|
| `classical.py` | Data prep (split by job, 70/15/15), Method 1 (TF-IDF cosine), Method 2 (TF-IDF + logistic regression), resume-only check |
| `prompt_llm.py` | Method 3: prompted Qwen2.5-1.5B-Instruct, zero-shot and 3-shot |
| `lora_llm.py` | Method 4: LoRA fine-tuning of Qwen2.5-1.5B-Instruct (options for rank, target modules, learning rate, training size) |
| `llm_common.py` | Shared prompt, Yes/No scoring, metrics, and the course run receipt (`cs7050_receipt.record_run`) |
| `figures.py` | `results_table.md` and figures 1–8, numbered as in the report |
| `demo_predict.py` | Live demo: scores a few test resumes with the trained adapter |
| `run_all.sh` | Runs everything in order |
| `results_*.json`, `*_test_scores.csv`, `results_table.md` | Results of the runs on the NRP JupyterHub (RTX 3090) |
| `log_*.txt` | Run logs, including the course receipt blocks |
| `figure1_*.png` … `figure8_*.png` | The report’s figures, numbered as in the report |

## How to run

First get the dataset into a `data/` folder:

    git clone --depth 1 https://github.com/helenaceovic/Multiview-Job-Resume-Matching-with-Contrastive-Learning dataset_repo
    cp -r dataset_repo/dataset data

Then, on an NRP JupyterHub GPU server (24 GB), in this folder next to the course's `cs7050_receipt.py`:

    bash run_all.sh YOUR_NETID

`classical.py` also runs on any CPU. Everything is written into the current folder.

## Notes

- `prompt_llm.py` and `lora_llm.py` are exactly the files that ran on the cluster, so they match the SHA-256 fingerprints in the run receipts.
- The GPU work was run with `run_nrp.sh` in Dec 2026; `run_all.sh` lists the same commands. Three planned sweep runs (lr 5e-5, 250 and 1,000 training pairs) did not complete because the GPU failed, so they are left out.
- The classical steps were run as separate scripts on the cluster; `classical.py` combines them with the same settings. With a different scikit-learn version the logistic regression can differ by one test pair (0.983 on the cluster, 0.985 elsewhere).
