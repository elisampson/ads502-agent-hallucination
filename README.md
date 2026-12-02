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
- **Early prediction:** models trained on only the first *k* steps of each run.

## Key results

| | Result |
|---|---|
| Best model | Logistic regression + text features |
| Cross-validated ROC-AUC | 0.73 |
| Test ROC-AUC / balanced accuracy | 0.69 / 0.60 |
| Most important factor | Which LLM powers the agent, then agent framework and domain |
| Early prediction | Pre-run information alone: AUC 0.68; first 10 steps: 0.70 (≈ full run) |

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
