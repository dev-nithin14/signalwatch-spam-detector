from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from signal_engine import SECTOR_PROFILES, analyze_sector_signals
from ui.components import (
    csv_bytes,
    pdf_bytes,
    render_activity_charts,
    render_copy_shortcut,
    render_empty_state,
    render_hero,
    render_model_comparison,
    render_result_panel,
)
from ui.styles import inject_styles


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "chosen_pipeline.joblib"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"
RESULTS_PATH = PROJECT_DIR / "reports" / "experiment_results.json"

st.set_page_config(
    page_title="SignalWatch | Message threat analysis",
    page_icon=":material/shield_lock:",
    layout="wide",
)


@st.cache_resource
def load_pipeline(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_experiment_results(results_path: str) -> dict[str, Any]:
    return json.loads(Path(results_path).read_text(encoding="utf-8"))


def clear_current_result() -> None:
    st.session_state["single_result"] = None


def use_example(message: str) -> None:
    st.session_state["message_input"] = message
    st.session_state["single_result"] = None


def clear_message() -> None:
    st.session_state["message_input"] = ""
    st.session_state["single_result"] = None


def explain_message(
    pipeline: Any, message: str, is_spam: bool
) -> list[dict[str, object]]:
    """Return weighted terms that support the saved linear SVM prediction."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    vector = vectorizer.transform([message])
    contributions = vector.multiply(classifier.coef_[0]).toarray()[0]
    terms = vectorizer.get_feature_names_out()

    if is_spam:
        indices = [index for index, value in enumerate(contributions) if value > 0]
        indices.sort(key=lambda index: contributions[index], reverse=True)
        direction = "Spam signal"
    else:
        indices = [index for index, value in enumerate(contributions) if value < 0]
        indices.sort(key=lambda index: contributions[index])
        direction = "Ham signal"

    return [
        {
            "term": str(terms[index]),
            "direction": direction,
            "strength": round(float(abs(contributions[index])), 4),
        }
        for index in indices[:6]
    ]


def analyze_message(pipeline: Any, message: str, sector: str) -> dict[str, Any]:
    prediction = int(pipeline.predict([message])[0])
    margin = float(pipeline.decision_function([message])[0])
    risk_score, signals = analyze_sector_signals(message, sector)
    model_is_spam = prediction == 1
    is_spam = model_is_spam or risk_score >= 40
    verdict = (
        "SPAM"
        if is_spam
        else "SUSPICIOUS"
        if risk_score > 0
        else "NOT SPAM"
    )
    recommendation = {
        "SPAM": "Do not click links, reply, or share sensitive information. Verify through an independent channel.",
        "SUSPICIOUS": "Pause before responding. Verify the sender and any link using a trusted route.",
        "NOT SPAM": "No strong indicators were found. Stay alert to unexpected requests or links.",
    }[verdict]
    return {
        "message": message.strip(),
        "is_spam": is_spam,
        "model_is_spam": model_is_spam,
        "model_label": "Spam" if model_is_spam else "Not spam",
        "confidence_index": round(100 * (1 - math.exp(-abs(margin)))),
        "risk_score": risk_score,
        "signals": signals,
        "sector": sector,
        "verdict": verdict,
        "recommendation": recommendation,
        "evidence": explain_message(pipeline, message, model_is_spam),
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def record_scan(result: dict[str, Any]) -> None:
    history = st.session_state["scan_history"]
    history.insert(
        0,
        {
            "time": result["time"],
            "message": result["message"],
            "result": result["verdict"],
            "is_spam": result["is_spam"],
            "model_prediction": result["model_label"],
            "sector": result["sector"],
            "risk_score": result["risk_score"],
            "confidence_index": result["confidence_index"],
        },
    )
    del history[20:]

    stats = st.session_state["scan_stats"]
    stats["total"] += 1
    stats["spam"] += int(result["is_spam"])
    stats["confidence_sum"] += result["confidence_index"]


def report_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "Time": result["time"],
        "Message": result["message"],
        "Sector": result["sector"],
        "Result": result["verdict"],
        "Model prediction": result["model_label"],
        "Sector signal score": result["risk_score"],
        "Model margin index": result["confidence_index"],
    }


def history_report_rows(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Time": item["time"],
            "Message": item["message"],
            "Sector": item["sector"],
            "Result": item["result"],
            "Model prediction": item["model_prediction"],
            "Sector signal score": item["risk_score"],
            "Model margin index": item["confidence_index"],
        }
        for item in history
    ]


def render_dashboard_strip(slot: Any) -> None:
    stats = st.session_state["scan_stats"]
    total = stats["total"]
    spam_rate = f"{stats['spam'] / total:.1%}" if total else "—"
    average_confidence = (
        f"{stats['confidence_sum'] / total:.0f}%" if total else "—"
    )

    with slot.container():
        with st.grid("auto", min_column_width=170, gap="small"):
            st.metric("Total scanned", f"{total:,}", border=True)
            st.metric(
                "Spam rate",
                spam_rate,
                help="Share of checks classified as spam by the existing model/rule decision.",
                border=True,
            )
            st.metric(
                "Average model margin index",
                average_confidence,
                help="An uncalibrated margin index, not a probability.",
                border=True,
            )


def render_single_workspace(
    pipeline: Any, sector: str, *, light_mode: bool
) -> None:
    st.subheader("Analyze a message", icon=":material/travel_explore:")
    st.caption(
        f"{sector} · {SECTOR_PROFILES[sector]['description']} "
        "No third-party analysis service is used."
    )

    message = st.text_area(
        "Message text",
        height=170,
        placeholder="Paste an SMS, email excerpt, or suspicious message here…",
        key="message_input",
        on_change=clear_current_result,
        help="Press Ctrl+Enter (Windows/Linux) or Cmd+Enter (Mac) to analyze.",
    )
    st.caption(f"{len(message):,} characters · {len(message.split()):,} words")

    samples = {
        "SMS & messaging": (
            "URGENT! Your mobile number has won a £1,000 cash prize. "
            "Reply CLAIM now or call 09061701461 before midnight!",
            "Hey, I'm running 10 mins late for our coffee. Want me to grab a latte?",
        ),
        "Email & phishing": (
            "Your account will be locked today. Verify your password at "
            "http://account-check.example.com immediately.",
            "Hi team, attached are the notes from this morning's meeting.",
        ),
        "Banking & payments": (
            "Bank alert: your account is frozen. Share your OTP immediately "
            "to release the transfer.",
            "Your monthly statement is ready in the banking app.",
        ),
        "Shopping & delivery": (
            "Your package delivery failed. Pay the customs fee now to "
            "reschedule: http://parcel-help.example.com",
            "Your order is on its way and should arrive tomorrow.",
        ),
        "Social & job scams": (
            "Remote job offer! Pay a registration fee today for guaranteed "
            "daily returns from crypto.",
            "Thanks for connecting. I enjoyed your post about the new role.",
        ),
    }
    spam_example, safe_example = samples[sector]
    example_left, example_right = st.columns(2, gap="small")
    example_left.button(
        "Try a spam example",
        key="load_spam_example",
        icon=":material/warning:",
        on_click=use_example,
        args=(spam_example,),
        width="stretch",
    )
    example_right.button(
        "Try a normal message",
        key="load_safe_example",
        icon=":material/chat_bubble:",
        on_click=use_example,
        args=(safe_example,),
        width="stretch",
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        analyze_clicked = st.button(
            "Analyze message",
            key="analyze_button",
            type="primary",
            icon=":material/search:",
            help="Keyboard shortcut: Ctrl/Cmd + Enter",
        )
        st.button(
            "Clear",
            key="clear_message",
            type="secondary",
            icon=":material/close:",
            on_click=clear_message,
        )

    submitted_result = False
    if analyze_clicked:
        if not message.strip():
            st.warning(
                "Enter a message before analyzing it.",
                icon=":material/info:",
            )
        else:
            with st.skeleton(height=360):
                result = analyze_message(pipeline, message, sector)
                st.session_state["single_result"] = result
                record_scan(result)
                render_result_panel(result)
            submitted_result = True

    result = st.session_state.get("single_result")
    if result and result["sector"] == sector:
        if not submitted_result:
            render_result_panel(result)
        rows = [report_row(result)]
        action_left, action_right = st.columns(2, gap="small")
        action_left.download_button(
            "Download CSV report",
            data=csv_bytes(rows),
            file_name="signalwatch-analysis.csv",
            mime="text/csv",
            icon=":material/download:",
            key="export_single_csv",
            width="stretch",
        )
        action_right.download_button(
            "Download PDF report",
            data=pdf_bytes(rows),
            file_name="signalwatch-analysis.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key="export_single_pdf",
            width="stretch",
        )
        copy_text = (
            f"SignalWatch result: {result['verdict']}\n"
            f"Sector: {result['sector']}\n"
            f"Sector signal score: {result['risk_score']}/100\n"
            f"Model margin index: {result['confidence_index']}% (uncalibrated)\n"
            f"Recommendation: {result['recommendation']}\n"
            f"Message: {result['message']}"
        )
        render_copy_shortcut(copy_text, enabled=True)
    else:
        render_copy_shortcut("", enabled=False)
        if not result:
            render_empty_state(
                "Ready when you are",
                "Paste a message above to see a clear verdict, the signals behind it, and a safe next step.",
                icon="shield",
            )
        elif result["sector"] != sector:
            render_empty_state(
                "Sector changed",
                "Analyze this message again to refresh the assessment for the selected sector.",
                icon="refresh",
            )

    st.caption(
        "Ctrl/Cmd + Enter analyzes the message. Scores are explanatory signals, not guarantees."
    )


def _read_uploaded_csv(uploaded_file: Any) -> pd.DataFrame | None:
    try:
        return pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"That CSV could not be read: {error}")
        return None


def _batch_row(result: dict[str, Any]) -> dict[str, Any]:
    display_result = {
        "SPAM": "Potential spam",
        "SUSPICIOUS": "Suspicious",
        "NOT SPAM": "Likely ham",
    }[result["verdict"]]
    return {
        "Message": result["message"],
        "Sector signal score": result["risk_score"],
        "Model margin index": result["confidence_index"],
        "Model": result["model_label"],
        "Result": display_result,
        "Sector": result["sector"],
        "Time": result["time"],
        "is_spam": result["is_spam"],
    }


def render_bulk_workspace(pipeline: Any, sector: str) -> None:
    st.subheader("Bulk message triage", icon=":material/playlist_add_check:")
    st.caption(
        "Upload a CSV with a message column or paste one message per line. "
        "Each row uses the same local classifier and sector indicators."
    )
    input_method = st.segmented_control(
        "Batch input",
        ["Upload CSV", "Paste messages"],
        default="Upload CSV",
        key="bulk_input_method",
    )

    messages: list[str] = []
    if input_method == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload message CSV",
            type=["csv"],
            key="bulk_csv_file",
            help="Choose the column that contains the message text.",
        )
        if uploaded_file is not None:
            uploaded = _read_uploaded_csv(uploaded_file)
            if uploaded is not None:
                if uploaded.empty or len(uploaded.columns) == 0:
                    st.warning("This CSV has no message rows.")
                else:
                    default_column = next(
                        (
                            column
                            for column in uploaded.columns
                            if str(column).strip().casefold()
                            in {"message", "text", "body", "content"}
                        ),
                        uploaded.columns[0],
                    )
                    selected_column = st.selectbox(
                        "Message column",
                        options=list(uploaded.columns),
                        index=list(uploaded.columns).index(default_column),
                        key="bulk_csv_column",
                    )
                    messages = [
                        text.strip()
                        for text in uploaded[selected_column]
                        .fillna("")
                        .astype(str)
                        .tolist()
                        if text.strip()
                    ]
    else:
        pasted_messages = st.text_area(
            "Messages, one per line",
            height=180,
            placeholder=(
                "URGENT: claim your prize now\n"
                "Are we still meeting for lunch tomorrow?"
            ),
            key="bulk_pasted_messages",
        )
        messages = [
            line.strip()
            for line in pasted_messages.splitlines()
            if line.strip()
        ]

    if messages:
        st.caption(f"{len(messages):,} non-empty messages ready to scan.")

    scan_clicked = st.button(
        "Scan batch",
        key="bulk_analyze_button",
        type="primary",
        icon=":material/search:",
        disabled=not messages,
    )
    if scan_clicked:
        progress = st.progress(0, text="Preparing local analysis…")
        rows = []
        for index, message_text in enumerate(messages, start=1):
            result = analyze_message(pipeline, message_text, sector)
            row = _batch_row(result)
            rows.append(row)
            record_scan(result)
            progress.progress(
                index / len(messages),
                text=f"Analyzed {index:,} of {len(messages):,} messages",
            )
        st.session_state["batch_results"] = {
            "sector": sector,
            "rows": rows,
        }

    batch_results = st.session_state.get("batch_results")
    if batch_results and batch_results["sector"] == sector:
        rows = batch_results["rows"]
        spam_count = sum(row["is_spam"] for row in rows)
        suspicious_count = sum(row["Result"] == "Suspicious" for row in rows)
        with st.grid("auto", min_column_width=170, gap="small"):
            st.metric("Scanned", f"{len(rows):,}", border=True)
            st.metric("Potential spam", f"{spam_count:,}", border=True)
            st.metric("Suspicious", f"{suspicious_count:,}", border=True)

        visible_rows = [
            {key: value for key, value in row.items() if key != "is_spam"}
            for row in rows
        ]
        st.dataframe(
            pd.DataFrame(visible_rows),
            column_config={
                "Message": st.column_config.TextColumn("Message", width="large"),
                "Sector signal score": st.column_config.ProgressColumn(
                    "Sector signal score",
                    min_value=0,
                    max_value=100,
                ),
                "Model margin index": st.column_config.ProgressColumn(
                    "Model margin index",
                    min_value=0,
                    max_value=100,
                ),
            },
            hide_index=True,
            alt="Batch message classifications with sector risk scores and model margin indexes",
        )

        exported_rows = [
            {key: value for key, value in row.items() if key != "is_spam"}
            for row in rows
        ]
        export_left, export_right = st.columns(2, gap="small")
        export_left.download_button(
            "Download results CSV",
            data=csv_bytes(exported_rows),
            file_name="signalwatch-batch-results.csv",
            mime="text/csv",
            icon=":material/download:",
            key="export_batch_csv",
            width="stretch",
        )
        export_right.download_button(
            "Download report PDF",
            data=pdf_bytes(exported_rows, "SignalWatch batch report"),
            file_name="signalwatch-batch-report.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key="export_batch_pdf",
            width="stretch",
        )
    elif batch_results and batch_results["sector"] != sector:
        render_empty_state(
            "Sector changed",
            "Scan this batch again to update its results for the selected sector.",
            icon="refresh",
        )
    else:
        render_empty_state(
            "No batch results yet",
            "Upload a CSV or paste messages to start a local batch scan.",
            icon="upload",
        )


def render_history_workspace(*, light_mode: bool) -> None:
    st.subheader("Scan history", icon=":material/history:")
    st.caption("The most recent 20 checks are kept in this browser session only.")
    history = st.session_state["scan_history"]
    render_activity_charts(history, light_mode=light_mode)

    search = st.text_input(
        "Search recent checks",
        type="search",
        placeholder="Search message, result, sector…",
        key="history_search",
    )
    search_term = search.casefold().strip()
    filtered_history = [
        item
        for item in history
        if not search_term
        or search_term
        in " ".join(
            [
                item["message"],
                item["result"],
                item["sector"],
                item["model_prediction"],
            ]
        ).casefold()
    ]

    if not filtered_history:
        render_empty_state(
            "No matching checks",
            "Try a different search, or scan a message to create your first history item.",
            icon="search",
        )
    else:
        table_rows = [
            {
                "Time": item["time"],
                "Result": item["result"],
                "Sector": item["sector"],
                "Signal score": item["risk_score"],
                "Margin index": item["confidence_index"],
                "Message": item["message"],
            }
            for item in filtered_history
        ]
        st.dataframe(
            pd.DataFrame(table_rows),
            column_config={
                "Message": st.column_config.TextColumn("Message", width="large"),
                "Signal score": st.column_config.ProgressColumn(
                    "Signal score",
                    min_value=0,
                    max_value=100,
                ),
                "Margin index": st.column_config.ProgressColumn(
                    "Margin index",
                    min_value=0,
                    max_value=100,
                ),
            },
            hide_index=True,
            alt="Most recent message checks with verdicts and risk indicators",
        )

        rows = history_report_rows(filtered_history)
        export_left, export_right = st.columns(2, gap="small")
        export_left.download_button(
            "Download history CSV",
            data=csv_bytes(rows),
            file_name="signalwatch-history.csv",
            mime="text/csv",
            icon=":material/download:",
            key="export_history_csv",
            width="stretch",
        )
        export_right.download_button(
            "Download history PDF",
            data=pdf_bytes(rows, "SignalWatch history report"),
            file_name="signalwatch-history.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key="export_history_pdf",
            width="stretch",
        )


def render_about_workspace(
    experiment: dict[str, Any],
    selected_model: str,
    results_by_name: dict[str, dict[str, Any]],
    dataset_summary: dict[str, Any],
    *,
    light_mode: bool,
) -> None:
    st.subheader("About the model", icon=":material/monitoring:")
    st.caption(
        "Held-out test metrics from the UCI SMS Spam Collection. "
        "Spam is the positive class."
    )

    selected_result = results_by_name[selected_model]
    with st.grid("auto", min_column_width=170, gap="small"):
        st.metric("Selected model", selected_model, border=True)
        st.metric("Accuracy", f"{selected_result['accuracy']:.2%}", border=True)
        st.metric("Spam recall", f"{selected_result['spam_recall']:.2%}", border=True)
        st.metric("Spam F1", f"{selected_result['spam_f1']:.2%}", border=True)

    with st.container(border=True):
        st.markdown("**Model comparison**")
        ordered_names = [
            "Logistic Regression (existing approach)",
            "Multinomial Naive Bayes",
            "Linear SVM",
        ]
        ordered_rows = [
            results_by_name[name]
            for name in ordered_names
            if name in results_by_name
        ]
        render_model_comparison(ordered_rows, light_mode=light_mode)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": row["model"],
                        "Accuracy": row["accuracy"],
                        "Spam precision": row["spam_precision"],
                        "Spam recall": row["spam_recall"],
                        "Spam F1": row["spam_f1"],
                    }
                    for row in ordered_rows
                ]
            ),
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="percent"),
                "Spam precision": st.column_config.NumberColumn(format="percent"),
                "Spam recall": st.column_config.NumberColumn(format="percent"),
                "Spam F1": st.column_config.NumberColumn(format="percent"),
            },
            hide_index=True,
            alt="Held-out test metrics for the three evaluated text classifiers",
        )

    svm_result = results_by_name["Linear SVM"]
    matrix = pd.DataFrame(
        svm_result["confusion_matrix"],
        index=["Actual ham", "Actual spam"],
        columns=["Predicted ham", "Predicted spam"],
    )
    confusion_column, corpus_column = st.columns(2, gap="medium")
    with confusion_column:
        with st.container(border=True):
            st.markdown("**Linear SVM confusion matrix**")
            st.dataframe(
                matrix,
                alt="Linear SVM confusion matrix with actual labels as rows and predicted labels as columns",
            )
    with corpus_column:
        with st.container(border=True):
            st.markdown("**Training corpus**")
            st.metric("Messages retained", f"{dataset_summary['rows_retained']:,}")
            st.metric(
                "Spam examples",
                f"{dataset_summary['class_counts']['spam']:,}",
            )
            st.metric(
                "Legitimate examples",
                f"{dataset_summary['class_counts']['ham']:,}",
            )

    st.info(
        "The classifier is trained on historical UCI SMS data, not modern email "
        "or every message sector. Sector indicators are transparent rules, and "
        "the margin index is uncalibrated. Treat results as clues, not guarantees.",
        icon=":material/info:",
    )
    st.caption(
        f"{experiment['experiment']['cross_validation_folds']}-fold training-only "
        "cross-validation selected the model by spam F1. The held-out test split "
        "was kept separate from model selection."
    )


st.session_state.setdefault("light_mode", False)
st.session_state.setdefault("message_input", "")
st.session_state.setdefault("single_result", None)
st.session_state.setdefault("scan_history", [])
st.session_state.setdefault(
    "scan_stats",
    {"total": 0, "spam": 0, "confidence_sum": 0.0},
)
st.session_state.setdefault("batch_results", None)
inject_styles(light_mode=st.session_state["light_mode"])

if not MODEL_PATH.exists():
    st.error("The trained pipeline is missing. Run `python train_models.py` first.")
    st.stop()
if not RESULTS_PATH.exists():
    st.error("The experiment results are missing. Run `python train_models.py` first.")
    st.stop()

pipeline = load_pipeline(str(MODEL_PATH))
experiment = load_experiment_results(str(RESULTS_PATH))
metadata = (
    json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if METADATA_PATH.exists()
    else {}
)
selected_model = metadata.get("selected_model", experiment["selected_model"])
results_by_name = {
    result["model"]: result for result in experiment["results"]
}
dataset_summary = experiment["dataset_summary"]
selected_test_result = results_by_name[selected_model]

with st.sidebar:
    st.markdown("## SignalWatch")
    st.caption("Message threat analysis")
    st.toggle(
        "Light appearance",
        key="light_mode",
        help="Switch the interface between its dark and light palettes.",
    )
    sector = st.selectbox(
        "Detection sector",
        options=list(SECTOR_PROFILES),
        key="threat_sector",
        on_change=clear_current_result,
        help="Sector rules add context; the trained classifier remains SMS-based.",
    )
    st.caption(SECTOR_PROFILES[sector]["description"])
    st.markdown("---")
    st.caption("PRIVATE BY DESIGN")
    st.caption("No third-party analysis API · History stays in this session.")
    st.caption(f"Classifier · {selected_model}")

render_hero(
    accuracy=selected_test_result["accuracy"],
    sectors=len(SECTOR_PROFILES),
)
dashboard_slot = st.empty()
workspace = st.segmented_control(
    "Workspace",
    ["Single message", "Bulk CSV", "History", "About / model"],
    default="Single message",
    key="workspace",
)

if workspace == "Single message":
    render_single_workspace(
        pipeline,
        sector,
        light_mode=st.session_state["light_mode"],
    )
elif workspace == "Bulk CSV":
    render_bulk_workspace(pipeline, sector)
elif workspace == "History":
    render_history_workspace(light_mode=st.session_state["light_mode"])
else:
    render_about_workspace(
        experiment,
        selected_model,
        results_by_name,
        dataset_summary,
        light_mode=st.session_state["light_mode"],
    )

render_dashboard_strip(dashboard_slot)
