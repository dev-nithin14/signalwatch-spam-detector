"""Load labeled message files, compare text models, and save the best pipeline."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_PATH = PROJECT_DIR / "chosen_pipeline.joblib"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"
RANDOM_STATE = 42
TEST_SIZE = 0.2
SPAM_LABEL = 1

LABEL_ALIASES = {
    "label": "label",
    "category": "label",
    "class": "label",
    "target": "label",
    "v1": "label",
    "type": "label",
    "message": "message",
    "text": "message",
    "body": "message",
    "content": "message",
    "v2": "message",
}


def normalize_label(value: Any) -> int:
    """Map common text/numeric labels to 1=spam and 0=ham."""
    label = str(value).strip().casefold().replace("_", " ")
    label = " ".join(label.split())
    if label in {"spam", "junk", "unsolicited", "1"}:
        return SPAM_LABEL
    if label in {"ham", "legitimate", "legit", "not spam", "non spam", "0"}:
        return 0
    raise ValueError(f"Unrecognized message label {value!r}; expected spam/ham or 1/0.")


def _read_labeled_table(content: bytes, source: str, separator: str) -> pd.DataFrame:
    table = pd.read_csv(
        io.BytesIO(content),
        sep=separator,
        header=None,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        engine="python",
        on_bad_lines="error",
    )
    if table.empty or table.shape[1] < 2:
        raise ValueError(f"{source} must contain at least a label and message column.")

    first_row = [str(value).strip().casefold() for value in table.iloc[0].tolist()]
    recognized_headers = [LABEL_ALIASES.get(value) for value in first_row]
    has_header = "label" in recognized_headers and "message" in recognized_headers
    if has_header:
        table.columns = first_row
        table = table.iloc[1:].reset_index(drop=True)
        label_column = next(
            name for name in table.columns if LABEL_ALIASES.get(name) == "label"
        )
        message_column = next(
            name for name in table.columns if LABEL_ALIASES.get(name) == "message"
        )
    else:
        label_column, message_column = table.columns[:2]

    return pd.DataFrame(
        {
            "label": table[label_column],
            "message": table[message_column],
            "source": source,
        }
    )


def _read_uci_collection(content: bytes, source: str) -> pd.DataFrame:
    rows = []
    for line_number, line in enumerate(
        content.decode("utf-8", errors="replace").splitlines(), start=1
    ):
        label, delimiter, message = line.partition("\t")
        if not delimiter:
            raise ValueError(
                f"Expected a tab-separated label and message in {source}, "
                f"line {line_number}."
            )
        rows.append({"label": label, "message": message, "source": source})
    return pd.DataFrame(rows, columns=["label", "message", "source"])


def _load_raw_frames(raw_dir: Path) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"No data directory found at {raw_dir}. Add the UCI ZIP or labeled CSV/TSV files."
        )

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_name = path.relative_to(raw_dir).as_posix()
        if path.suffix.casefold() == ".zip":
            with zipfile.ZipFile(path) as archive:
                entries = [
                    name
                    for name in archive.namelist()
                    if Path(name).name.casefold() == "smsspamcollection"
                ]
                for entry in entries:
                    frames.append(
                        _read_uci_collection(
                            archive.read(entry),
                            f"{relative_name}::{entry}",
                        )
                    )
        elif path.suffix.casefold() in {".csv", ".tsv"}:
            separator = "\t" if path.suffix.casefold() == ".tsv" else ","
            frames.append(
                _read_labeled_table(path.read_bytes(), relative_name, separator)
            )

    if not frames:
        raise FileNotFoundError(
            f"No supported labeled data found in {raw_dir}. "
            "Use the UCI ZIP or add CSV/TSV files with label and message columns."
        )
    return frames


def clean_rows(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize labels/text, drop empty and duplicate messages, and summarize sources."""
    if not frames:
        raise ValueError("At least one labeled dataset is required.")

    combined = pd.concat(frames, ignore_index=True)
    required = {"label", "message", "source"}
    if not required.issubset(combined.columns):
        raise ValueError(f"Dataset rows must contain columns: {sorted(required)}")

    loaded_count = len(combined)
    combined["message"] = (
        combined["message"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    empty_mask = combined["message"].eq("")
    empty_removed = int(empty_mask.sum())
    combined = combined.loc[~empty_mask].copy()

    combined["label"] = combined["label"].map(normalize_label)
    combined["_dedupe_key"] = combined["message"].str.casefold()
    conflicting = combined.groupby("_dedupe_key")["label"].nunique()
    if (conflicting > 1).any():
        example = combined.loc[
            combined["_dedupe_key"].isin(conflicting[conflicting > 1].index), "message"
        ].iloc[0]
        raise ValueError(
            "Identical messages have conflicting labels; resolve them before training. "
            f"Example: {example[:100]!r}"
        )

    duplicate_removed = int(combined.duplicated("_dedupe_key").sum())
    combined = combined.drop_duplicates("_dedupe_key", keep="first")
    combined = combined.drop(columns="_dedupe_key").reset_index(drop=True)

    class_counts = {
        "ham": int((combined["label"] == 0).sum()),
        "spam": int((combined["label"] == SPAM_LABEL).sum()),
    }
    source_counts: dict[str, dict[str, int]] = {}
    for source, source_rows in combined.groupby("source", sort=True):
        source_counts[str(source)] = {
            "ham": int((source_rows["label"] == 0).sum()),
            "spam": int((source_rows["label"] == SPAM_LABEL).sum()),
            "rows": int(len(source_rows)),
        }

    summary = {
        "rows_loaded": loaded_count,
        "empty_rows_removed": empty_removed,
        "duplicate_rows_removed": duplicate_removed,
        "rows_retained": len(combined),
        "class_counts": class_counts,
        "sources": source_counts,
    }
    return combined, summary


def load_datasets(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    return clean_rows(_load_raw_frames(raw_dir))


def make_models() -> dict[str, Pipeline]:
    """Build matching TF-IDF pipelines; vectorizers fit only on each training fold."""
    vectorizer_options = {
        "min_df": 1,
        "stop_words": "english",
        "lowercase": True,
    }
    return {
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_options)),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Logistic Regression (existing approach)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_options)),
                ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_options)),
                ("classifier", LinearSVC(random_state=RANDOM_STATE)),
            ]
        ),
    }


def evaluate_models(
    messages: pd.Series, labels: pd.Series, summary: dict[str, Any]
) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    cross_validation = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in make_models().items():
        cv_scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cross_validation,
            scoring={"f1": "f1", "recall": "recall"},
            return_train_score=False,
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        matrix = confusion_matrix(y_test, predictions, labels=[0, SPAM_LABEL])
        result = {
            "model": name,
            "cv_f1_mean": float(cv_scores["test_f1"].mean()),
            "cv_f1_std": float(cv_scores["test_f1"].std()),
            "cv_spam_recall_mean": float(cv_scores["test_recall"].mean()),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "spam_precision": float(
                precision_score(y_test, predictions, pos_label=SPAM_LABEL, zero_division=0)
            ),
            "spam_recall": float(
                recall_score(y_test, predictions, pos_label=SPAM_LABEL, zero_division=0)
            ),
            "spam_f1": float(
                f1_score(y_test, predictions, pos_label=SPAM_LABEL, zero_division=0)
            ),
            "confusion_matrix": matrix.astype(int).tolist(),
        }
        results.append(result)
        fitted_models[name] = pipeline

    best_result = max(
        results,
        key=lambda result: (
            result["cv_f1_mean"],
            result["cv_spam_recall_mean"],
        ),
    )
    chosen_model = best_result["model"]
    chosen_pipeline = fitted_models[chosen_model]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen_pipeline, MODEL_PATH)
    report = {
        "dataset_summary": summary,
        "experiment": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "stratified": True,
            "cross_validation_folds": 5,
            "selection_metric": "mean cross-validated spam F1 on training split",
            "positive_label": "spam (1)",
            "confusion_matrix_label_order": ["ham (0)", "spam (1)"],
            "train_class_counts": {
                "ham": int((y_train == 0).sum()),
                "spam": int((y_train == SPAM_LABEL).sum()),
            },
            "test_class_counts": {
                "ham": int((y_test == 0).sum()),
                "spam": int((y_test == SPAM_LABEL).sum()),
            },
        },
        "selected_model": chosen_model,
        "scikit_learn_version": sklearn.__version__,
        "results": results,
    }
    REPORT_DIR.joinpath("experiment_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(results).to_csv(REPORT_DIR / "experiment_results.csv", index=False)
    METADATA_PATH.write_text(
        json.dumps(
            {
                "selected_model": chosen_model,
                "scikit_learn_version": sklearn.__version__,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def print_report(report: dict[str, Any]) -> None:
    summary = report["dataset_summary"]
    print("Data loading and cleaning")
    print(
        f"Loaded {summary['rows_loaded']} rows; removed "
        f"{summary['empty_rows_removed']} empty and "
        f"{summary['duplicate_rows_removed']} duplicate rows; "
        f"retained {summary['rows_retained']}."
    )
    print(f"Class counts: {summary['class_counts']}")
    print("Retained rows by source:")
    for source, counts in summary["sources"].items():
        print(f"  {source}: {counts}")

    print("\nTest metrics (spam is the positive class)")
    for result in report["results"]:
        print(
            f"{result['model']}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"spam precision={result['spam_precision']:.4f}, "
            f"spam recall={result['spam_recall']:.4f}, "
            f"spam F1={result['spam_f1']:.4f}, "
            f"confusion matrix={result['confusion_matrix']}"
        )
    print(
        f"\nSelected by training-only cross-validation: "
        f"{report['selected_model']}"
    )
    print(f"Saved compatible pipeline to {MODEL_PATH}")
    print(f"Saved metrics to {REPORT_DIR}")


def main() -> None:
    data, summary = load_datasets()
    if data["label"].nunique() != 2:
        raise ValueError("Training requires both ham and spam examples.")
    report = evaluate_models(data["message"], data["label"], summary)
    print_report(report)


if __name__ == "__main__":
    main()
