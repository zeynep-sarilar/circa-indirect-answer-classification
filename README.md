# CIRCA: Indirect Answer Classification

A machine-learning study on four-way classification of indirect answers in the CIRCA corpus. The project compares classical classifiers, a PyTorch MLP, a frozen MiniLM sentence encoder with pair features and logistic regression, and unsupervised clustering.

## Dataset and experimental protocol

- Source: [CIRCA](https://github.com/google-research-datasets/circa) (Louis et al., 2020).
- 28,554 instances from the four `goldstandard1` labels: Yes, No, Conditional, and Middle.
- Stratified train/validation/test split: 19,987 / 4,283 / 4,284; random seed 470.
- The exact dataset IDs and partitions are available in [outputs/circa_split_ids.csv](outputs/circa_split_ids.csv).
- Model selection uses validation macro-F1. Final classical classifiers and the MiniLM classifier are refitted on train + validation. The MLP restores the validation-selected checkpoint trained on train only.

## Selected results

| Method | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| kNN | 0.4286 | 0.4548 | 0.5875 |
| Logistic regression (TF-IDF/SVD) | 0.4033 | 0.4422 | 0.6275 |
| Decision tree | 0.4069 | 0.3948 | 0.5327 |
| Random forest | 0.4503 | 0.4489 | 0.6664 |
| Histogram gradient boosting | 0.5003 | 0.5234 | 0.6655 |
| Linear SVM (TF-IDF/SVD) | 0.4466 | 0.4424 | 0.5882 |
| Tuned MLP | 0.5229 | 0.5175 | 0.6678 |
| MiniLM pair features + LR | 0.6498 | 0.6582 | 0.7621 |
| **Improved Linear SVM** | **0.6884** | **0.7170** | **0.8009** |

The strongest model uses up to 20,000 unigram and bigram TF-IDF features with stop words retained. The final re-evaluation verified the exact split IDs and used scikit-learn 1.8.0. The historical SVM result was 0.7173 test macro-F1. Both versions are documented in the results. The rare Middle class remains challenging.

![Improved SVM test confusion matrix](outputs/circa_svm_confusion.png)

## Reproduce the experiments

Run the notebooks in order from the repository root. A Jupyter or Colab environment with the dependencies in `requirements.txt` is needed; for the SVM/kNN recheck, use `requirements-recheck.txt`. The historical U10 run used scikit-learn 1.6.1, while the final CPU-based re-evaluation used 1.8.0. The original neural package versions were not recorded; the revised notebooks log them when run. See `environment.json`.

**Note on exact numbers.** Results on the raw TF-IDF features (notebook 05) reproduce closely across versions; the documented recheck with scikit-learn 1.8.0 gave 0.7170 test macro-F1 for the improved SVM (0.7173 in the original run). Results on the TruncatedSVD features (kNN, LR, decision tree, RF, GB, SVD-based SVM, MLP, and the clustering analysis) can shift between library versions, because the randomized SVD produces slightly different features; in that case the selected hyperparameters can also change. The values in the table above are the recorded runs in `outputs/`. Those files are an immutable reference; notebooks 04 and 05 write new runs to `rerun_outputs/` and verify IDs against the committed manifest. Do not overwrite the archived files.

1. [01_preprocessing_classical.ipynb](01_preprocessing_classical.ipynb) — obtain CIRCA, prepare the fixed split and feature matrix, run kNN, LR and decision tree.
2. [02_ensembles_svm.ipynb](02_ensembles_svm.ipynb) — random forest, gradient boosting, linear SVM, and historical representation sweep.
3. [03_mlp_tuning.ipynb](03_mlp_tuning.ipynb) — tune MLP hyperparameters on validation data.
4. [04_minilm_clustering.ipynb](04_minilm_clustering.ipynb) — K-means/Ward clustering, MiniLM pair representation and classification (GPU optional), historical comparison table.
5. [05_final_svm_error_analysis.ipynb](05_final_svm_error_analysis.ipynb) — verify IDs against the manifest, recompute best SVM and kNN metrics, and perform error analysis.

Large dataset/embedding files are not duplicated in Git. The notebooks regenerate them. Recorded results are included separately in `outputs/`; notebook execution outputs have been removed in this repository copy. Historical notebooks are retained under `historical/` for provenance. The historic MiniLM run uses a different stratified split and is **not** used for the final comparison.

## Important outputs

- [Revised comparative metrics](outputs/part_b_form_revised.json)
- [SVM and kNN verification](outputs/svm_knn_results.json)
- [TF-IDF feature ablation](outputs/ablation_recheck.json)
- [Clustering results](outputs/circa_clustering_results.json) and [K-means sweep figure](outputs/circa_clustering_sweep.png)
- [MiniLM test confusion matrix](outputs/circa_minilm_confusion.png)

## Reference

A. Louis, D. Roth, and F. Radlinski, “I’d rather just go to bed”: Understanding Indirect Answers, EMNLP 2020. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.601/).
