"""ecgpipe: feature extraction and classification of 12-lead ECGs (EC 503 project).

Modules
-------
paths       where the data, model checkpoints and results live on the cluster
markers     the 40 interpretable clinical markers measured from one ECG
ecgfm       learned features: embeddings from the frozen ECG-FM foundation model
features    loading the five feature sets and the train-only preprocessing steps
models      the nine classifiers and the hyperparameter values we search over
evaluation  metrics, decision thresholds and bootstrap confidence intervals
"""
