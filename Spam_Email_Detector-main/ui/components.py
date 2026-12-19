from __future__ import annotations

import csv
import html
import io
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ui.styles import THEMES


_SIGNAL_PATTERNS = [
    (
        "url",
        re.compile(
            r"(?i)\b(?:https?://|www\.)[^\s<]+|\b[\w-]+\.(?:com|net|org|info|biz|co|io|ly|in|ru|xyz)\b"
        ),
    ),
    (
        "urgency",
        re.compile(
            r"(?i)\b(?:urgent|immediately|expires?|limited time|act fast|act now|final notice|don't delay|do not delay|now)\b"
        ),
    ),
    (
        "money",
        re.compile(
            r"(?i)\b(?:cash|money|bank|refund|transfer|payment|fee|deposit|loan|prize|reward|gift card)\b|[$₹€£]"
        ),
    ),
    ("caps", re.compile(r"\b[A-Z]{3,}\b")),
]

_COPY_AND_SHORTCUT = st.components.v2.component(
    "signalwatch.copy_and_shortcut",
    html="""
    <div class="sw-copy-component">
        <button class="sw-copy-button" type="button">Copy result</button>
        <span class="sw-copy-status" aria-live="polite"></span>
    </div>
    """,
    css="""
    .sw-copy-component {
        display: flex;
        align-items: center;
        gap: 9px;
        min-height: 40px;
        color: var(--st-text-color);
        font: inherit;
    }
    .sw-copy-button {
        min-height: 38px;
        padding: 0 14px;
        border: 1px solid var(--st-border-color);
        border-radius: 10px;
        background: var(--st-secondary-background-color);
        color: var(--st-text-color);
        font: inherit;
        font-weight: 600;
        cursor: pointer;
        transition: transform 150ms ease, border-color 150ms ease;
    }
    .sw-copy-button:hover {
        transform: translateY(-1px);
        border-color: var(--st-primary-color);
    }
    .sw-copy-button:focus-visible {
        outline: 2px solid var(--st-primary-color);
        outline-offset: 3px;
    }
    .sw-copy-status {
        font-size: 0.82rem;
    }
    """,
    js="""
    export default function (component) {
        const { data, parentElement } = component;
        const button = parentElement.querySelector(".sw-copy-button");
        const status = parentElement.querySelector(".sw-copy-status");

        button.hidden = !data.enabled;
        button.onclick = async () => {
            try {
                if (!navigator.clipboard || !navigator.clipboard.writeText) {
                    throw new Error("Clipboard access is unavailable.");
                }
                await navigator.clipboard.writeText(data.copy_text);
                status.textContent = "Copied to clipboard.";
            } catch {
                status.textContent = "Copy unavailable. Check browser permissions.";
            }
        };

        const previousHandler = parentElement.__signalwatchKeyHandler;
        if (previousHandler) {
            document.removeEventListener("keydown", previousHandler);
        }

        const keyHandler = (event) => {
            const target = event.target;
            if (
                (event.ctrlKey || event.metaKey) &&
                event.key === "Enter" &&
                target instanceof Element &&
                target.closest(".st-key-message_input")
            ) {
                event.preventDefault();
                const analyzeButton = document.querySelector(
                    ".st-key-analyze_button button"
                );
                if (analyzeButton && !analyzeButton.disabled) {
                    analyzeButton.click();
                }
            }
        };
        document.addEventListener("keydown", keyHandler);
        parentElement.__signalwatchKeyHandler = keyHandler;

        return () => {
            document.removeEventListener("keydown", keyHandler);
            parentElement.__signalwatchKeyHandler = null;
        };
    }
    """,
)


def render_hero(*, accuracy: float, sectors: int) -> None:
    st.markdown(
        f"""
        <section class="sw-hero" aria-label="SignalWatch overview">
            <div class="sw-hero-eyebrow">Private message threat analysis</div>
            <h1>SignalWatch</h1>
            <p>Spot the signals behind a suspicious message before you act.</p>
            <div class="sw-trust-row">
                <span class="sw-trust-badge"><span class="sw-trust-dot"></span>Real-time analysis</span>
                <span class="sw-trust-badge"><span class="sw-trust-dot"></span>No external analysis API</span>
                <span class="sw-trust-badge"><span class="sw-trust-dot"></span>{accuracy:.2%} held-out accuracy</span>
                <span class="sw-trust-badge">{sectors} threat sectors</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, icon: str = "shield") -> None:
    st.markdown(
        f"""
        <div class="sw-empty-state" role="status">
            <span class="sw-empty-icon" aria-hidden="true">{html.escape(icon[:1].upper())}</span>
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _highlight_message(message: str) -> tuple[str, list[str]]:
    matches: list[tuple[int, int, str]] = []
    for kind, pattern in _SIGNAL_PATTERNS:
        matches.extend((match.start(), match.end(), kind) for match in pattern.finditer(message))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    parts: list[str] = []
    labels: list[str] = []
    position = 0
    for start, end, kind in matches:
        if start < position:
            continue
        parts.append(html.escape(message[position:start]).replace("\n", "<br>"))
        parts.append(
            f'<mark class="sw-highlight sw-highlight-{kind}">'
            f"{html.escape(message[start:end])}</mark>"
        )
        labels.append(kind)
        position = end
    parts.append(html.escape(message[position:]).replace("\n", "<br>"))
    return "".join(parts), labels


def render_result_panel(result: dict[str, Any]) -> None:
    verdict = result["verdict"]
    if verdict == "SPAM":
        tone, icon = "spam", "!"
        description = "High-risk message detected"
    elif verdict == "SUSPICIOUS":
        tone, icon = "suspicious", "?"
        description = "Some risk signals need a closer look"
    else:
        tone, icon = "safe", "✓"
        description = "No strong spam indicators found"

    highlighted_message, highlight_types = _highlight_message(result["message"])
    signal_labels = [str(signal["label"]) for signal in result["signals"]]
    signal_labels.extend(
        {
            "url": "Contains a URL",
            "urgency": "Urgency language",
            "money": "Money-related terms",
            "caps": "ALL-CAPS wording",
        }[kind]
        for kind in dict.fromkeys(highlight_types)
    )
    chips = "".join(
        f'<span class="sw-chip">{html.escape(label)}</span>'
        for label in dict.fromkeys(signal_labels)
    )
    if not chips:
        chips = '<span class="sw-chip">No notable risk signals</span>'

    html_content = f"""
    <section class="sw-result sw-result-{tone}" aria-label="Message analysis result">
        <div class="sw-result-top">
            <div class="sw-verdict-wrap">
                <span class="sw-verdict-icon sw-verdict-{tone}" aria-hidden="true">{icon}</span>
                <div>
                    <div class="sw-eyebrow">Threat assessment</div>
                    <h2 class="sw-verdict-title">{verdict}</h2>
                    <p class="sw-verdict-description">{description}</p>
                </div>
            </div>
            <div>
                <div class="sw-gauge" role="img" aria-label="Uncalibrated model margin index: {result['confidence_index']} out of 100">
                    <span class="sw-gauge-value">{result['confidence_index']}%</span>
                </div>
                <div class="sw-gauge-caption">Model margin index</div>
            </div>
        </div>
        <div class="sw-result-grid">
            <div>
                <p class="sw-section-label">Why it was flagged</p>
                <div class="sw-message-preview">{highlighted_message}</div>
                <div class="sw-chip-row" style="margin-top: 10px">{chips}</div>
            </div>
            <div>
                <p class="sw-section-label">Recommended next step</p>
                <div class="sw-recommendation">{html.escape(result['recommendation'])}</div>
                <p class="sw-disclaimer">Sector score: {result['risk_score']}/100 · SMS model: {html.escape(result['model_label'])}. The margin index is uncalibrated and is not a probability.</p>
            </div>
        </div>
    </section>
    """
    st.markdown(html_content, unsafe_allow_html=True)

    evidence = result["evidence"]
    if evidence:
        with st.expander("Model evidence", expanded=False):
            st.caption("Terms that contributed most to the saved linear SVM decision.")
            st.markdown(
                " · ".join(
                    f"`{html.escape(str(item['term']))}` ({item['direction'].lower()})"
                    for item in evidence
                )
            )
    if result["signals"]:
        with st.expander("Sector indicators", expanded=False):
            for signal in result["signals"]:
                st.markdown(
                    f"- **{signal['label']}** · +{signal['weight']} indicator points"
                )


def render_copy_shortcut(copy_text: str, *, enabled: bool) -> None:
    _COPY_AND_SHORTCUT(
        data={"copy_text": copy_text, "enabled": enabled},
        key="signalwatch_copy_shortcut",
    )


def csv_bytes(rows: Sequence[dict[str, Any]]) -> bytes:
    output = io.StringIO(newline="")
    if not rows:
        return b""
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def pdf_bytes(rows: Sequence[dict[str, Any]], title: str = "SignalWatch analysis report") -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SignalWatchTitle",
            parent=styles["Title"],
            alignment=TA_LEFT,
            textColor=colors.HexColor("#3730A3"),
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SignalWatchBody",
            parent=styles["BodyText"],
            leading=15,
            spaceAfter=8,
        )
    )
    story: list[Any] = [
        Paragraph(html.escape(title), styles["SignalWatchTitle"]),
        Paragraph(
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
            "Local session report",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]
    for index, row in enumerate(rows, start=1):
        message = html.escape(str(row.get("Message", ""))).replace("\n", "<br/>")
        story.append(Paragraph(f"Message {index}", styles["Heading2"]))
        details = [
            ["Result", str(row.get("Result", ""))],
            ["Model prediction", str(row.get("Model prediction", row.get("Model", "")))],
            ["Sector", str(row.get("Sector", ""))],
            ["Sector signal score", str(row.get("Sector signal score", row.get("Signal score", "")))],
            ["Model margin index", f"{row.get('Model margin index', row.get('Confidence index', ''))}"],
            ["Message", Paragraph(message or "—", styles["SignalWatchBody"])],
        ]
        table = Table(details, colWidths=[1.55 * inch, 5.2 * inch], repeatRows=0)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F2F8")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#172033")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#DDE2EC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.extend((table, Spacer(1, 16)))
    story.append(
        Paragraph(
            "The classifier was trained on the historical UCI SMS Spam Collection. "
            "Sector indicator scores and the model margin index are not probabilities "
            "or guarantees of fraud.",
            styles["BodyText"],
        )
    )
    document.build(story)
    return buffer.getvalue()


def _plot_layout(light_mode: bool) -> dict[str, Any]:
    theme = THEMES["light" if light_mode else "dark"]
    return {
        "template": "plotly_white" if light_mode else "plotly_dark",
        "paper_bgcolor": theme["plot"],
        "plot_bgcolor": theme["plot"],
        "font": {"color": theme["text"], "family": "Inter, sans-serif"},
        "margin": {"l": 8, "r": 8, "t": 12, "b": 8},
        "height": 250,
        "showlegend": False,
    }


def render_activity_charts(
    history: Sequence[dict[str, Any]], *, light_mode: bool = False
) -> None:
    if not history:
        render_empty_state(
            "Your activity will appear here",
            "Run a message or batch scan to see the breakdown and confidence trend.",
            icon="chart",
        )
        return

    theme = THEMES["light" if light_mode else "dark"]
    total = len(history)
    spam_count = sum(item["is_spam"] for item in history)
    figure = go.Figure(
        go.Pie(
            labels=["Potential spam", "Not flagged"],
            values=[spam_count, total - spam_count],
            hole=0.76,
            sort=False,
            marker={"colors": [theme["danger"], theme["safe"]], "line": {"width": 0}},
            textinfo="none",
            hovertemplate="%{label}: %{value}<extra></extra>",
        )
    )
    figure.update_layout(**_plot_layout(light_mode))
    figure.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px'>checks</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"color": theme["text"], "size": 20},
    )

    ordered_history = list(reversed(history))
    trend = go.Figure(
        go.Scatter(
            x=[item["time"] for item in ordered_history],
            y=[item["confidence_index"] for item in ordered_history],
            mode="lines+markers",
            line={"color": theme["accent"], "width": 3, "shape": "spline"},
            marker={"color": theme["accent"], "size": 7},
            fill="tozeroy",
            fillcolor=f"rgba(91, 86, 232, 0.12)" if not light_mode else "rgba(81, 71, 216, 0.10)",
            hovertemplate="%{x}<br>Margin index: %{y}%<extra></extra>",
        )
    )
    trend.update_layout(**_plot_layout(light_mode))
    trend.update_yaxes(range=[0, 100], ticksuffix="%", gridcolor=theme["border"])
    trend.update_xaxes(showgrid=False)

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("**Scan outcomes**")
            st.plotly_chart(
                figure,
                width="stretch",
                config={"displayModeBar": False},
                alt="Share of recent checks classified as potential spam versus not flagged",
            )
    with right:
        with st.container(border=True):
            st.markdown("**Model margin trend**")
            st.plotly_chart(
                trend,
                width="stretch",
                config={"displayModeBar": False},
                alt="Uncalibrated model margin index across the 20 most recent checks",
            )


def render_model_comparison(
    rows: Sequence[dict[str, Any]], *, light_mode: bool = False
) -> None:
    theme = THEMES["light" if light_mode else "dark"]
    figure = go.Figure()
    for metric, color in (
        ("accuracy", theme["accent"]),
        ("spam_f1", theme["safe"]),
    ):
        figure.add_trace(
            go.Bar(
                name="Accuracy" if metric == "accuracy" else "Spam F1",
                x=[row["model"] for row in rows],
                y=[row[metric] * 100 for row in rows],
                marker_color=color,
                hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
            )
        )
    figure.update_layout(
        **{
            **_plot_layout(light_mode),
            "barmode": "group",
            "height": 320,
            "showlegend": True,
            "legend": {"orientation": "h", "y": 1.12, "x": 0},
        }
    )
    figure.update_yaxes(range=[0, 100], ticksuffix="%", gridcolor=theme["border"])
    figure.update_xaxes(showgrid=False)
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False},
        alt="Held-out accuracy and spam F1 comparison across the three evaluated models",
    )
