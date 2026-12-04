# Can We Predict When AI Agents Will Hallucinate Before They Fail?

**ADS 502 – Applied Data Mining · University of San Diego · Final Team Project (Team 3)**

Team: William Sampson · Alexander Martinez · Mehrara Rahmani Piani

## Project overview

AI agents built on large language models solve tasks step by step: they reason, call tools (web search, code, file operations) and read the results. A mistake in one step can carry through to a confident but wrong final answer, which is a **hallucination**.

This project uses classification models to answer three questions:

1. Can we predict whether an agent's run will end in a hallucination?
2. Which characteristics of a run are most associated with hallucination?
3. How early in a run can a useful prediction be made?

## Dataset

**AgentHallu** (Liu et al., 2026): 693 human-labeled agent runs (443 hallucinated, 250 not) from 9 agent frameworks and 7 LLMs across 5 task domains. The data is downloaded automatically from the [AgentHallu GitHub repository](https://github.com/liuxuannan/AgentHallu) (CC BY 4.0) when the notebook runs. It is not stored in this repo.

## Methods

- **Cleaning:** label encoding, removal of leakage columns (fields only present for hallucinated runs, and the answer key), flattening mixed-type fields, and grouping duplicate questions so they never appear in both the training and test data.
- **Feature engineering:** 15 behavior features per run (steps, tool calls, tool errors, repeated calls, text lengths, hedging words), plus agent framework, model and domain, plus TF-IDF text features.
- **Models:** majority baseline, logistic regression, k-NN, naive Bayes, decision tree, random forest, gradient boosting, neural network (MLP), and logistic regression with text.
- **Validation:** 20% held-out test set, 5-fold stratified group cross-validation and grid-search tuning, with ROC-AUC, balanced accuracy, F1, recall and precision as metrics.
- **Early detection:** evaluated only on the training split with 5-fold grouped cross-validation. The strict version excludes hallucinated runs whose labeled failure step is at or before *k* (or unknown) and clean runs with *k* or fewer steps, so both classes are still running at step *k*; `hallucination_step` is used only to filter evaluation rows, never as a feature. The Sections 5–6 full-run model is retrospective because it uses the complete history and final answer.
- **Exploratory feature tests:** Mann–Whitney p-values are reported with Benjamini–Hochberg adjustment.

## Key results

| | Result |
|---|---|
| Best model | Logistic regression + text features |
| Cross-validated ROC-AUC | 0.73 |
| Test ROC-AUC / balanced accuracy | 0.69 / 0.60 |
| Most important factor | Which LLM powers the agent, then agent framework and domain |
| Early-in-run ROC-AUC | Training split: 0.706 at *k* = 0; 0.725 at *k* = 10 |
| Strict early-detection ROC-AUC | 0.706 at *k* = 0; 0.695–0.702 at *k* = 1–2; 0.59–0.65 at *k* = 3–8; 0.492 at *k* = 10 (67 of 555 training runs remain). No improvement over pre-run information alone |
| Adjusted exploratory associations | Question length (BH *p* = 0.0246) and final-answer hedging (BH *p* = 0.0481); history hedging is not significant after adjustment (BH *p* = 0.1049) |

Strict early-detection scores are calculated on a different, shrinking subset at each *k* and should not be compared directly across *k*. They are exploratory and use training data only; the held-out test set is not used in Section 7.

## How to run

**Google Colab (easiest):** open `Team3_AgentHallu.ipynb` in Colab and choose *Runtime → Run all*.

**Locally:**

```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
jupyter notebook Team3_AgentHallu.ipynb
```

Git must be installed, because the notebook clones the dataset on its first run. The full run takes about 2–3 minutes.

## Repository contents

| File | Description |
|---|---|
| `Team3_AgentHallu.ipynb` | All code, comments and results |
| `requirements.txt` | Python packages used |
| `README.md` | This file |

## References

Liu, X., Yang, X., Li, Z., Li, P., & He, R. (2026). AgentHallu: Benchmarking automated hallucination attribution of LLM-based agents. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing* (pp. 21290–21315). Association for Computational Linguistics. https://aclanthology.org/2026.emnlp-main.925/
