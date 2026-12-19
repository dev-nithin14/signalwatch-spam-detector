# Spam message detector

A beginner-friendly Streamlit app and reproducible text-classification experiment
for labeling SMS/email text as spam or ham.

## What changed from the original project

The original notebook loaded `/content/mail_data.csv` with `Category` and
`Message` columns, mapped spam to `0` and ham to `1`, and fitted a TF-IDF
vectorizer and Logistic Regression model. It used a random 80/20 split without
stratification and printed training accuracy; it did not report test-set metrics.
The app loaded separate legacy `model.pkl` and `vectorizer.pkl` files. Those
artifacts are retained, but the updated app uses the newly trained
`chosen_pipeline.joblib` so the classifier and vectorizer cannot get out of sync.

The app also provides detection workspaces for SMS/messaging, email/phishing,
banking/payments, shopping/delivery, and social/job scams. Each workspace shows
the sector-specific indicators matched in a message and a transparent rule
score; batch scans include both that score and the SMS model's output. The
classifier itself is still trained only on the UCI SMS corpus—the additional
sector workspaces are rule-based indicators, not independently trained or
validated sector models. Scores are not probabilities or guarantees.

The interface includes a single-message scanner, CSV/pasted batch triage,
session-only history (up to 20 checks), model details, and local report exports.
Its activity dashboard and history are scoped to the current browser session;
message text is not sent to an external analysis service. The per-message
margin index is uncalibrated and should not be read as a probability.

## Dataset sources and usage

### Used in this experiment: UCI SMS Spam Collection

- Source: [UCI Machine Learning Repository - SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- Citation: Almeida, T. and Hidalgo, J. (2011), DOI
  [10.24432/C5CC84](https://doi.org/10.24432/C5CC84).
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute
  the dataset creators and UCI when sharing derived work.
- The corpus contains 5,574 tab-separated rows with a `ham`/`spam` label followed
  by message text. This project maps `ham` to `0` and `spam` to `1`.
- The source archive is kept at `data/raw/uci_sms_spam_collection.zip`. It was
  downloaded from UCI after approval and is not modified by the training script.

### Optional candidate: SpamAssassin Public Corpus

- Source: [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/)
  and its [corpus notes](https://spamassassin.apache.org/old/publiccorpus/readme.html).
- The corpus is arranged in `spam`, `easy_ham`, and `hard_ham` mail folders.
  Map `spam` to `1` and both ham folders to `0`; extract the email body as text
  before exporting to a labeled CSV/TSV with `label` and `message` columns.
- The corpus notes that copyright remains with the original message senders and
  do not provide a blanket license for redistribution. It was **not downloaded
  or included** in this project. Check rights and terms before using or sharing
  those messages. A CSV/TSV you are permitted to use can be placed in
  `data/raw`; the loader will combine it with the UCI data.

No unverified sources or generated examples are used as training data.

## Cleaning and experiment setup

Run `python train_models.py` from this folder. The script reads the UCI archive
and any labeled `.csv`/`.tsv` files under `data/raw`, then:

- maps common text labels and numeric `1`/`0` labels to spam `1` and ham `0`;
- collapses repeated whitespace, trims messages, removes empty rows, and removes
  duplicate messages without discarding conflicting labels silently;
- reports retained class counts and rows by dataset source;
- makes a reproducible stratified 80/20 train/test split (`random_state=42`);
- compares Multinomial Naive Bayes, Logistic Regression (the existing approach),
  and Linear SVM using the same TF-IDF settings;
- selects by mean spam F1 across five stratified folds on the training split
  only. Each fold fits its own vectorizer inside its model pipeline. The test
  split is used only for the final reported metrics.

Spam is the positive class for precision, recall, and F1. The report includes
accuracy, spam precision, spam recall, spam F1, and a confusion matrix in
`[ham, spam]` row/column order. F1 is the selection metric because it balances
missed spam (false negatives) against legitimate messages incorrectly flagged
as spam (false positives). If missing spam is the assignment's primary concern,
spam recall is also important; high recall should not be pursued without
considering false positives.

### Measured results

Results are generated from the included UCI corpus by the command above and
saved to `reports/experiment_results.csv` and
`reports/experiment_results.json`. The selected model is recorded in
`model_metadata.json`; the compatible fitted pipeline is saved as
`chosen_pipeline.joblib`.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Multinomial Naive Bayes | 0.9632 | 1.0000 | 0.7031 | 0.8257 | `[[904, 0], [38, 90]]` |
| Logistic Regression (existing approach) | 0.9583 | 0.9885 | 0.6719 | 0.8000 | `[[903, 1], [42, 86]]` |
| Linear SVM | 0.9845 | 0.9828 | 0.8906 | 0.9344 | `[[902, 2], [14, 114]]` |

The Linear SVM had the highest training-only mean cross-validated spam F1
(0.9146; Naive Bayes 0.8122; Logistic Regression 0.7667) and was selected.
On the held-out test set it also had the highest spam recall and F1. This is a
measured improvement over the Logistic Regression baseline for this split, not
a guarantee of improvement on new data.

The test numbers are specific to this corpus and split; they do not prove
generalization to modern email, other languages, or new spam campaigns.

## Install and run

The tested environment is Python 3.14.6 with the exact dependencies below.
Use a virtual environment and install the pinned versions:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

If PowerShell blocks activation, run commands with the environment interpreter
directly, for example `.\.venv\Scripts\python.exe train_models.py` and
`.\.venv\Scripts\python.exe -m streamlit run app.py`.

`requirements.txt` pins the versions used to generate the model artifact and
the UI's Plotly/report export dependencies.
Retrain after changing scikit-learn versions or adding training data; do not
load the legacy pickle files with a different scikit-learn version.

## Notebook and tests

`Minor_project.ipynb` is a short notebook guide to the same repeatable training
script and generated report. Run the tests with:

```powershell
python -m unittest discover -s tests
```

## Deploy on Render

The repository root includes a Render Blueprint in `render.yaml`. In Render,
create a new Blueprint from this GitHub repository and apply the
`signalwatch-spam-detector` web service. The Blueprint installs the pinned
requirements from `Spam_Email_Detector-main` and starts Streamlit on Render's
assigned port. The free instance may sleep when idle, so its first request
after inactivity can take longer.

When hosted, message text is sent to the SignalWatch service on Render for
inference. The app does not call a separate analysis API, and history remains
in session memory rather than persistent storage.

## Limitations

The included source is a historical SMS dataset, is class-imbalanced, and does
not represent today's full email/SMS population. A random split may place
near-duplicate or related messages on both sides even after exact duplicate
removal. Confidence values shown for probabilistic classifiers are model
estimates and are not calibrated guarantees. Do not use this assignment model
as the sole basis for blocking real messages.
