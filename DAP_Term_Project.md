# Reproduce Two Classic Collaborative-Filtering Papers

** DATA ACQUISITION AND PROCESSING · TERM PROJECT**  

| | | | |
| :--- | :--- | :--- | :--- |
| **Worth** | 20% of the course grade | **Teams** | 2 students recommended; working alone is allowed |
| **Dataset** | MovieLens-100K — 943 users, 1,682 films, 100,000 ratings | **Tools** | Python / Colab — pandas, NumPy, matplotlib |
| **Published** | 26.11.2026 on the LMS | **Due** | **25.12.2026, 23:59** — one `.zip` uploaded to the LMS (see §6); presentation in Week 14 |

> **The goal in one sentence**  
> In a team of two (or alone), re-implement the neighbourhood-based recommenders of **Herlocker et al. (1999)** and **Sarwar et al. (2001)** on MovieLens-100K, re-run their experiments one component at a time, and report honestly which of their findings hold on today's public data — and why some do not.

---

## 1 · The two papers

Both papers come from the GroupLens group at the University of Minnesota, both use MovieLens and both report the mean absolute error (MAE), so they can be read — and reproduced — side by side. They are in the course folder and were discussed in detail in the Week 8 lecture.

- **Paper 1 — Herlocker, Konstan, Borchers & Riedl (SIGIR 1999), “An Algorithmic Framework for Performing Collaborative Filtering”.** User-based kNN as three steps — weight users, select neighbours, normalize and predict — with several variants per step, each measured while the others are held fixed.
- **Paper 2 — Sarwar, Karypis, Konstan & Riedl (WWW 2001), “Item-Based Collaborative Filtering Recommendation Algorithms”.** Item-item similarities (cosine, correlation, adjusted cosine), weighted-sum and regression predictions, a pre-computed model of the *l* most similar items, and a comparison with user-based CF across data densities. Its data set is exactly MovieLens-100K.

---

## 2 · What you will build

- **A data pipeline** — download `ml-100k.zip` from `grouplens.org` in the notebook, load `u.data`, check and describe the data (sparsity, rating distribution, ratings per user and per film), and split it into train and test.
- **One tunable kNN engine, written by you in NumPy/pandas**, with switches for every component in §4: user-based (similarity kind, significance weighting, best-n or threshold, normalization) and item-based (similarity kind, k, model size).
- **Three baselines** — global mean, item mean and Herlocker's bias-from-mean average — on the same split.
- **An evaluation harness** — MAE, RMSE and coverage for any configuration and any seed.
- Libraries such as `scikit-surprise` may be used only to cross-check your numbers, never as the kNN engine itself.

---

## 3 · Experimental protocol (the same for every experiment)

- **Split:** a random split of the ratings with training share *x* (*x* = 0.8 unless the experiment varies it), as in Sarwar et al. Run every comparison on **three seeds** (1, 2, 3) and report the mean (and the spread).
- **Default configuration** (Herlocker's recommendation): Pearson similarity, *n*/50 significance weighting, best-30 neighbours, deviation-from-mean. Item-based default: adjusted cosine, *k* = 30, weighted sum of positive similarities.
- **One component at a time.** Vary exactly one switch; keep all others at the default.
- **Never tune on the test set.** If you choose a parameter, choose it on a validation split of the training data — as Sarwar did.
- **Report coverage next to every MAE.** A prediction that cannot be made is not an error of zero.
- **Sanity check:** with the defaults on *x* = 0.8, both user-based and item-based MAE should fall roughly between 0.72 and 0.75; bias-from-mean should be near 0.76. Far outside that range, look for a bug first.

---

## 4 · The experiments

Do all nine experiments. For each: a table, a chart, the paper's finding, your finding, and one or two sentences on why they agree or differ.

| ID | Experiment | Variants | Paper's finding |
| :--- | :--- | :--- | :--- |
| **H1** | **User similarity** | Pearson · Spearman · raw cosine | Spearman ≈ Pearson; others worse |
| **H2** | **Significance weighting** | none · *n*/50 (with each similarity) | a large gain — often larger than the choice of similarity |
| **H3** | **Neighbour selection** | best-n: *k* = 5 … 200, all · threshold \|w\| > 0 … 0.5 (with coverage) | best-n wins; a high threshold loses most of the coverage |
| **H4** | **Rating normalization** | none · deviation-from-mean · z-score | deviation-from-mean ≫ none; z-score adds little |
| **H5** | **Non-personalized baselines** | global mean · item mean · bias-from-mean | bias-from-mean clearly beats the item average |
| **S1** | **Item similarity** | adjusted cosine · cosine · Pearson (co-rated) | adjusted cosine clearly best |
| **S2** | **Item neighbourhood size** | *k* = 10 … 200 | improves up to ~30, then flat |
| **S3** | **Item vs user across density** | *x* = 0.2, 0.3, 0.5, 0.8, 0.9 (+ bias-from-mean) | item-item better at every *x* |
| **S4** | **Model size** | *l* = 25, 50, 75, 100, 150, 200, all (MAE + coverage) | a small model is almost as accurate |

---

## 5 · The pipeline your notebook must contain

| Stage | What to do | Course link |
| :--- | :--- | :--- |
| **1 · Acquire** | download and load ML-100K; report sizes and files used | Wk 2 / Lab 1–2 |
| **2 · Understand** | sparsity, rating distribution, ratings per user / per film, one or two plots | Wk 3 / Lab 3 |
| **3 · Clean** | check duplicates and impossible values; keep blanks blank (never fill with 0) | Wk 5 / Lab 5 |
| **4 · Transform** | user means and z-scores (normalization), significance weights | Wk 6 / Lab 6 |
| **5 · Reduce** | model size *l*: keep only the *l* most similar films per film (S4) | Wk 7 / Lab 7 |
| **6 · Recommend** | the tunable user-based and item-based engine; top-N for one example user | Wk 8 / Lab 8 |
| **7 · Evaluate** | split, seeds, MAE / RMSE / coverage, baselines, the §4 experiments | Wk 8 |

---

## 6 · What to submit — one `.zip` file on the LMS

Everything is submitted **once**, as a single `.zip` file uploaded to the LMS by **25.12.2026, 23:59**.  
The zip must contain exactly the items below.

| # | File in the zip | Contents |
| :--- | :--- | :--- |
| **1** | `notebook.ipynb` | the Colab notebook, **saved with its outputs**; it runs top-to-bottom on a fresh runtime and downloads ML-100K itself; name(s) and student number(s) in the first cell |
| **2** | `report.pdf` | the report, 6–8 pages: the data, your implementation choices, one section per paper with a **“paper vs ours” table** (`finding` · `paper` · `ours` · `holds?`), charts, and an honest limitations section (protocol differences, under-specified details, noise between seeds) |
| **3** | `slides.pdf` | the slides of your Week 14 presentation (PDF; PPTX also accepted) |
| **4** | `README.txt` | name(s) and student number(s); how to run the notebook; for teams, one line per member on who did what |

- **File name:** `DAP_Project_<StudentNo1>_<StudentNo2>.zip` for a team, `DAP_Project_<StudentNo>.zip` if you work alone.
- **Teams:** both members upload the **same** `.zip`, so that each of you has a submission on the LMS.
- **Do not include** the MovieLens data or other downloaded files — the notebook fetches the data itself.
- **Check before uploading:** unzip your file on another computer, open the notebook and the PDFs, and confirm nothing is missing.
- **Presentation (Week 14, ~10 minutes)** — your three most interesting findings, including at least one that did not reproduce; in a team, both members speak. Present from the slides you submitted.

---

## 7 · Timeline

| By | Step | What to have done |
| :--- | :--- | :--- |
| **03.12.2026** | **Team & reading** | form your team of 2 — or decide to work alone — and e-mail the instructor; read both papers; run the Lab 8 starter notebook |
| **10.12.2026** | **Data & baselines** | data description of ML-100K + the three baselines on your split |
| **17.12.2026** | **Paper 1** | user-based engine + experiments H1–H5 |
| **25.12.2026** | **Paper 2 + submission** | item-based engine + experiments S1–S4; report and slides; **upload the `.zip` by 23:59** |
| **Week 14** | **Presentation** | 10-minute presentation in class |

*Only the final `.zip` is uploaded. The earlier dates are the recommended pace — bring your questions to the lab hour.*

---

## 8 · Grading (of the 20% project grade)

| Component | Weight | What we look for |
| :--- | :--- | :--- |
| **Data pipeline** | 15% | honest acquire / understand / clean of ML-100K; a correct train/test split |
| **Implementation** | 25% | a correct, tunable user-based AND item-based engine; formulas match the papers |
| **Herlocker replication** | 20% | H1–H5 done one component at a time, with coverage, on 3 seeds, compared with the paper |
| **Sarwar replication** | 20% | S1–S4 including the density sweep and model size, compared with the paper |
| **Report** | 10% | clear “paper vs ours” tables, reasons for every difference, limitations |
| **Presentation** | 10% | a clear 10-minute story; in a team, both members contribute |

*Students who work alone do the same nine experiments and are graded on the same scale. A finding that does not reproduce is not a lost point: a clean experiment with an honest explanation earns full credit, whatever the outcome.*

---

## 9 · How to do well — and what fails

- **Read with a pen.** Every formula you need is in the two papers (19 pages). Where a paper is silent — negative weights, how adjusted-cosine norms are taken — make a choice, write it down, and test it if you can.
- **Baselines first.** If your kNN does not beat bias-from-mean, something is wrong.
- **Change one thing at a time** and repeat on three seeds; a 0.003 difference may be noise.
- **No leakage.** Means, similarities and parameters are computed on the training data only.
- **Write your own code.** Discussing ideas is fine; copying another team's code is plagiarism and fails the project. Cite any source you adapt.

**References.** J. L. Herlocker, J. A. Konstan, A. Borchers, J. Riedl, “An Algorithmic Framework for Performing Collaborative Filtering,” *Proc. ACM SIGIR 1999*, pp. 230–237. · B. Sarwar, G. Karypis, J. Konstan, J. Riedl, “Item-Based Collaborative Filtering Recommendation Algorithms,” *Proc. WWW10*, 2001, pp. 285–295. · F. M. Harper, J. A. Konstan, “The MovieLens Datasets: History and Context,” *ACM TiiS 5(4)*, 2015. · Questions? Office hours Thursday 10:00–11:00, or by appointment.
