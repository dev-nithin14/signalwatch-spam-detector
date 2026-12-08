from pathlib import Path
import csv
import io
import json
import re
from datetime import datetime

import joblib
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "chosen_pipeline.joblib"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"
RESULTS_PATH = PROJECT_DIR / "reports" / "experiment_results.json"

st.set_page_config(
    page_title="SignalWatch | Spam message detector",
    page_icon=":material/shield:",
    layout="wide",
)


@st.cache_resource
def load_pipeline(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_experiment_results(results_path: str) -> dict:
    return json.loads(Path(results_path).read_text(encoding="utf-8"))


def use_example(message: str) -> None:
    st.session_state["message_input"] = message
    st.session_state["single_result"] = None


def clear_message() -> None:
    st.session_state["message_input"] = ""
    st.session_state["single_result"] = None


def fingerprint_signals(message: str) -> list[dict[str, object]]:
    checks = [
        (
            "Links",
            r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|info|biz|co|io|ly|in|ru|xyz)\b",
        ),
        ("Phone numbers", r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"),
        (
            "Money language",
            r"(?i)\b(?:cash|money|bank|refund|transfer|payment|fee|deposit|loan|account)\b|[$₹€£]",
        ),
        (
            "Urgency",
            r"(?i)\b(?:urgent|immediately|now|today|expires?|limited time|act fast|act now|final notice|don't delay|do not delay)\b",
        ),
        (
            "Prize language",
            r"(?i)\b(?:prize|winner|won|claim|free|gift|reward|bonus|lottery|congratulations)\b",
        ),
    ]
    signals = [
        {"label": label, "detected": bool(re.search(pattern, message))}
        for label, pattern in checks
    ]
    letters = [character for character in message if character.isalpha()]
    uppercase_ratio = sum(character.isupper() for character in letters) / max(
        1, len(letters)
    )
    unusual_formatting = message.count("!") >= 3 or (
        len(letters) >= 12 and uppercase_ratio >= 0.55
    )
    signals.append(
        {"label": "Punctuation and caps", "detected": unusual_formatting}
    )
    return signals


def explain_message(
    pipeline, message: str, is_spam: bool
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


def save_scan(message: str, is_spam: bool) -> None:
    history = st.session_state.setdefault("scan_history", [])
    history.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Message": message.strip().replace("\n", " ")[:100],
            "Result": "Spam" if is_spam else "Ham",
        },
    )
    del history[5:]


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
selected_model = metadata.get("selected_model", "Linear SVM")
results_by_name = {result["model"]: result for result in experiment["results"]}
dataset_summary = experiment["dataset_summary"]

st.badge("LOCAL MESSAGE SECURITY", icon=":material/shield:", color="blue")
st.title("SignalWatch", icon=":material/radar:")
st.write(
    "Check a message for spam signals. Your text is classified by the saved model "
    "in this app and is not sent to an external analysis service."
)

scanner_column, insights_column = st.columns([1.25, 1], gap="large")

with scanner_column:
    with st.container(border=True):
        st.subheader("Message scanner", icon=":material/travel_explore:")
        st.caption("Analyze one message or scan several messages, one per line.")
        scan_mode = st.segmented_control(
            "Scan mode",
            options=["Single message", "Batch scan"],
            default="Single message",
            key="scan_mode",
        )

        if scan_mode == "Single message":
            with st.form("message_form", border=False):
                message = st.text_area(
                    "Message text",
                    height=150,
                    placeholder="Paste an SMS or short message here...",
                    key="message_input",
                )
                analyze_column, clear_column = st.columns([3, 1])
                with analyze_column:
                    submitted = st.form_submit_button(
                        "Analyze message",
                        type="primary",
                        icon=":material/search:",
                        width="stretch",
                    )
                with clear_column:
                    st.form_submit_button(
                        "Clear",
                        on_click=clear_message,
                        width="stretch",
                    )

            if submitted:
                if not message.strip():
                    st.warning("Enter a message before analyzing it.")
                else:
                    prediction = int(pipeline.predict([message])[0])
                    is_spam = prediction == 1
                    st.session_state["single_result"] = {
                        "message": message.strip(),
                        "is_spam": is_spam,
                        "evidence": explain_message(pipeline, message, is_spam),
                        "signals": fingerprint_signals(message),
                    }
                    save_scan(message, is_spam)

            result = st.session_state.get("single_result")
            if result:
                st.markdown("#### Analysis result")
                if result["is_spam"]:
                    st.error(
                        "Potential spam. Be cautious with links and requests in this message.",
                        icon=":material/gpp_bad:",
                    )
                else:
                    st.success(
                        "Likely ham. The model classifies this message as not spam.",
                        icon=":material/verified_user:",
                    )

                with st.expander("Why this result?", expanded=True):
                    st.caption(
                        "The terms below influenced the model prediction; signal checks "
                        "are clues, not proof."
                    )
                    evidence = result["evidence"]
                    if evidence:
                        max_strength = max(float(row["strength"]) for row in evidence)
                        for row in evidence:
                            st.progress(
                                float(row["strength"]) / max_strength,
                                text=f"{row['term']} · {row['direction']}",
                            )
                    else:
                        st.caption(
                            "No individual weighted terms stood out in this message."
                        )

                    with st.grid("auto", min_column_width=160, gap="small"):
                        for signal in result["signals"]:
                            with st.container(border=True):
                                st.markdown(f"**{signal['label']}**")
                                if signal["detected"]:
                                    st.warning("Detected")
                                else:
                                    st.caption("None found")

            st.markdown("**Try a sample message**")
            spam_example = (
                "URGENT! Your mobile number has won a £1,000 cash prize. "
                "Reply CLAIM now or call 09061701461 before midnight!"
            )
            ham_example = (
                "Hey, I'm running 10 mins late for our coffee. "
                "Want me to grab you a latte on the way?"
            )
            sample_columns = st.columns(2)
            with sample_columns[0]:
                st.button(
                    "Spam sample",
                    key="load_spam",
                    icon=":material/warning:",
                    on_click=use_example,
                    args=(spam_example,),
                    width="stretch",
                )
            with sample_columns[1]:
                st.button(
                    "Ham sample",
                    key="load_ham",
                    icon=":material/chat_bubble:",
                    on_click=use_example,
                    args=(ham_example,),
                    width="stretch",
                )

        else:
            with st.form("batch_form", border=False):
                batch_text = st.text_area(
                    "Messages (one per line)",
                    height=190,
                    placeholder=(
                        "Free entry now, claim your prize!\n"
                        "Are we still meeting tomorrow?"
                    ),
                    key="batch_input",
                )
                batch_submit = st.form_submit_button(
                    "Scan batch",
                    type="primary",
                    icon=":material/playlist_add_check:",
                    width="stretch",
                )

            if batch_submit:
                messages = [
                    line.strip() for line in batch_text.splitlines() if line.strip()
                ]
                if not messages:
                    st.warning("Paste at least one non-empty message.")
                else:
                    predictions = pipeline.predict(messages)
                    st.session_state["batch_results"] = [
                        {
                            "Message": message,
                            "Prediction": "Spam" if int(prediction) == 1 else "Ham",
                        }
                        for message, prediction in zip(
                            messages, predictions, strict=True
                        )
                    ]

            batch_results = st.session_state.get("batch_results")
            if batch_results is not None:
                spam_count = sum(
                    row["Prediction"] == "Spam" for row in batch_results
                )
                batch_metrics = st.columns(3)
                batch_metrics[0].metric(
                    "Messages scanned", len(batch_results), border=True
                )
                batch_metrics[1].metric(
                    "Potential spam", spam_count, border=True
                )
                batch_metrics[2].metric(
                    "Likely ham", len(batch_results) - spam_count, border=True
                )
                for index, row in enumerate(batch_results, start=1):
                    icon = (
                        ":material/gpp_bad:"
                        if row["Prediction"] == "Spam"
                        else ":material/verified_user:"
                    )
                    with st.expander(f"{index}. {row['Prediction']}", icon=icon):
                        st.text(row["Message"])

                csv_buffer = io.StringIO(newline="")
                writer = csv.DictWriter(
                    csv_buffer, fieldnames=["Message", "Prediction"]
                )
                writer.writeheader()
                writer.writerows(batch_results)
                st.download_button(
                    "Download scan results",
                    data=csv_buffer.getvalue().encode("utf-8"),
                    file_name="signalwatch_scan_results.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )

    history = st.session_state.get("scan_history", [])
    if history:
        with st.container(border=True):
            st.subheader("Recent scans", icon=":material/history:")
            st.caption("Recent results are kept only for this browser session.")
            for item in history:
                with st.container(border=True):
                    st.caption(item["Time"])
                    if item["Result"] == "Spam":
                        st.error("Potential spam", icon=":material/gpp_bad:")
                    else:
                        st.success("Likely ham", icon=":material/verified_user:")
                    st.text(item["Message"])

    with st.expander("Quick safety checklist", icon=":material/security:"):
        st.markdown(
            "- Be cautious with urgent requests for money, passwords, or codes.\n"
            "- Check the sender and destination before opening links.\n"
            "- A model prediction is a clue, not a guarantee."
        )

with insights_column:
    with st.container(border=True):
        st.subheader("Model performance", icon=":material/monitoring:")
        st.caption(
            "Held-out test results — UCI SMS Spam Collection. "
            "Spam is the positive class."
        )

        ordered_models = [
            "Logistic Regression (existing approach)",
            "Multinomial Naive Bayes",
            "Linear SVM",
        ]
        display_names = {
            "Logistic Regression (existing approach)": "Logistic Regression",
            "Multinomial Naive Bayes": "Multinomial Naive Bayes",
            "Linear SVM": "Linear SVM",
        }
        comparison_rows = [
            results_by_name[name]
            for name in ordered_models
            if name in results_by_name
        ]
        if len(comparison_rows) != len(ordered_models):
            st.error("The saved experiment report is missing one or more model results.")
        else:
            with st.grid("auto", min_column_width=190, gap="small"):
                for result in comparison_rows:
                    with st.container(border=True):
                        st.markdown(f"**{display_names[result['model']]}**")
                        st.metric("Accuracy", f"{result['accuracy']:.2%}")
                        st.metric("Spam F1", f"{result['spam_f1']:.2%}")

            chart_models = ["Logistic Reg.", "Multinomial NB", "Linear SVM"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": 95, "right": 20, "top": 44, "bottom": 32},
                    "xAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 100,
                        "name": "Score (%)",
                        "axisLabel": {"formatter": "{value}%"},
                    },
                    "yAxis": {
                        "type": "category",
                        "inverse": True,
                        "data": chart_models,
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Accuracy",
                            "data": [
                                round(result["accuracy"] * 100, 2)
                                for result in comparison_rows
                            ],
                        },
                        {
                            "type": "bar",
                            "name": "Spam F1",
                            "data": [
                                round(result["spam_f1"] * 100, 2)
                                for result in comparison_rows
                            ],
                        },
                    ],
                },
                height=280,
                alt="Linear SVM has the highest held-out accuracy and spam F1",
            )
            svm_result = results_by_name["Linear SVM"]
            st.caption(
                f"Selected model: {selected_model}. Linear SVM's held-out spam F1 "
                f"was {svm_result['spam_f1']:.2%}."
            )

        st.caption(
            "These results describe this dataset and split, not guaranteed "
            "real-world performance."
        )
        st.caption(
            "The original notebook reported training accuracy only; its test "
            "accuracy is unknown."
        )

    with st.container(border=True):
        st.subheader("Dataset and method", icon=":material/database:")
        dataset_metrics = st.columns(2)
        dataset_metrics[0].metric(
            "Original UCI messages",
            f"{dataset_summary['rows_loaded']:,}",
            border=True,
        )
        dataset_metrics[1].metric(
            "Retained after cleaning",
            f"{dataset_summary['rows_retained']:,}",
            border=True,
        )
        st.caption(
            f"{dataset_summary['duplicate_rows_removed']:,} duplicate and "
            f"{dataset_summary['empty_rows_removed']:,} empty messages removed."
        )

        class_counts = dataset_summary["class_counts"]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "legend": {"bottom": 0},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["45%", "72%"],
                        "label": {"formatter": "{b}: {c}"},
                        "data": [
                            {"name": "Ham", "value": class_counts["ham"]},
                            {"name": "Spam", "value": class_counts["spam"]},
                        ],
                    }
                ],
            },
            height=250,
            alt="UCI SMS dataset has more ham messages than spam messages",
        )
        st.markdown(
            "**Source:** UCI SMS Spam Collection, DOI 10.24432/C5CC84, CC BY 4.0."
        )
        st.write(
            "The experiment used a reproducible stratified 80/20 split. TF-IDF "
            "was fit only on training data; the held-out test data was reserved "
            "for final metrics."
        )
        st.caption(
            "This historical SMS dataset may not represent every current email "
            "or spam campaign."
        )

st.caption(
    f"Model: {selected_model} · Text is evaluated by the saved local pipeline."
)
