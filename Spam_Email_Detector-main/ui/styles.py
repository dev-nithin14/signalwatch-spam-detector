from __future__ import annotations

import streamlit as st


THEMES = {
    "dark": {
        "background": "#0B0D12",
        "surface": "#11151D",
        "surface_raised": "#171C26",
        "text": "#F4F6FA",
        "muted": "#A1A9B8",
        "border": "#28303D",
        "accent": "#5B56E8",
        "accent_hover": "#736EFF",
        "danger": "#FF6B73",
        "danger_text": "#FFB4B8",
        "safe": "#35C98A",
        "safe_text": "#88E2B8",
        "warning": "#F5B942",
        "warning_text": "#FFD889",
        "track": "#272D39",
        "plot": "#11151D",
    },
    "light": {
        "background": "#F6F7FB",
        "surface": "#FFFFFF",
        "surface_raised": "#F0F2F8",
        "text": "#172033",
        "muted": "#556176",
        "border": "#DDE2EC",
        "accent": "#5147D8",
        "accent_hover": "#4036C3",
        "danger": "#C62836",
        "danger_text": "#9B1C28",
        "safe": "#167849",
        "safe_text": "#125D39",
        "warning": "#946000",
        "warning_text": "#744B00",
        "track": "#E2E6EF",
        "plot": "#FFFFFF",
    },
}


def inject_styles(light_mode: bool = False) -> None:
    theme = THEMES["light" if light_mode else "dark"]
    css = """
    :root {
        --sw-background: %(background)s;
        --sw-surface: %(surface)s;
        --sw-surface-raised: %(surface_raised)s;
        --sw-text: %(text)s;
        --sw-muted: %(muted)s;
        --sw-border: %(border)s;
        --sw-accent: %(accent)s;
        --sw-accent-hover: %(accent_hover)s;
        --sw-danger: %(danger)s;
        --sw-danger-text: %(danger_text)s;
        --sw-safe: %(safe)s;
        --sw-safe-text: %(safe_text)s;
        --sw-warning: %(warning)s;
        --sw-warning-text: %(warning_text)s;
        --sw-track: %(track)s;
        --sw-plot: %(plot)s;
        color-scheme: %(scheme)s;
    }

    .stApp {
        --st-background-color: var(--sw-background);
        --st-secondary-background-color: var(--sw-surface);
        --st-text-color: var(--sw-text);
        --st-primary-color: var(--sw-accent);
        --st-border-color: var(--sw-border);
        background: var(--sw-background);
        color: var(--sw-text);
    }

    body,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section[data-testid="stSidebar"] {
        background-color: var(--sw-background) !important;
        color: var(--sw-text);
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--sw-border);
    }

    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    label,
    p,
    h1,
    h2,
    h3,
    h4 {
        color: var(--sw-text);
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] {
        color: var(--sw-muted);
    }

    .stTextArea textarea,
    .stTextInput input,
    .stSelectbox [role="combobox"],
    .stMultiSelect [role="combobox"] {
        background: var(--sw-surface);
        color: var(--sw-text);
        border-color: var(--sw-border);
        border-radius: 12px;
    }

    :focus-visible {
        outline: 2px solid var(--sw-accent-hover) !important;
        outline-offset: 3px;
    }

    header,
    footer,
    #MainMenu {
        display: none !important;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        display: none !important;
    }

    .st-key-analyze_button button {
        min-height: 48px;
        border-radius: 12px;
        font-weight: 650;
        box-shadow: 0 8px 22px color-mix(in srgb, var(--sw-accent) 24%%, transparent);
        transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease;
    }

    .st-key-analyze_button button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 26px color-mix(in srgb, var(--sw-accent) 34%%, transparent);
    }

    .st-key-load_spam_example button,
    .st-key-load_safe_example button,
    .st-key-clear_message button,
    .st-key-export_single_csv button,
    .st-key-export_single_pdf button,
    .st-key-export_history_csv button,
    .st-key-export_history_pdf button {
        border-radius: 10px;
        transition: transform 150ms ease, border-color 150ms ease;
    }

    .st-key-load_spam_example button:hover,
    .st-key-load_safe_example button:hover,
    .st-key-clear_message button:hover,
    .st-key-export_single_csv button:hover,
    .st-key-export_single_pdf button:hover,
    .st-key-export_history_csv button:hover,
    .st-key-export_history_pdf button:hover {
        transform: translateY(-1px);
        border-color: var(--sw-accent);
    }

    .sw-hero {
        padding: 28px 30px;
        margin: 4px 0 18px;
        border: 1px solid var(--sw-border);
        border-radius: 16px;
        background:
            radial-gradient(ellipse at 86%% 15%%, color-mix(in srgb, var(--sw-accent) 16%%, transparent), transparent 38%%),
            linear-gradient(135deg, var(--sw-surface), var(--sw-background));
        box-shadow: 0 18px 48px rgba(0, 0, 0, 0.12);
        animation: sw-enter 420ms ease both;
    }

    .sw-hero-eyebrow,
    .sw-eyebrow {
        color: var(--sw-muted);
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .sw-hero h1 {
        margin: 8px 0 4px;
        font-size: clamp(2.2rem, 5vw, 3.25rem);
        font-weight: 750;
        letter-spacing: -0.055em;
        line-height: 1.05;
    }

    .sw-hero p {
        max-width: 720px;
        margin: 10px 0 18px;
        color: var(--sw-muted);
        font-size: 1rem;
        line-height: 1.65;
    }

    .sw-trust-row,
    .sw-chip-row,
    .sw-actions-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
    }

    .sw-trust-badge,
    .sw-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 10px;
        border: 1px solid var(--sw-border);
        border-radius: 999px;
        background: var(--sw-surface-raised);
        color: var(--sw-text);
        font-size: 0.78rem;
        font-weight: 600;
    }

    .sw-trust-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%%;
        background: var(--sw-safe);
        box-shadow: 0 0 0 3px color-mix(in srgb, var(--sw-safe) 16%%, transparent);
    }

    .sw-result {
        padding: 22px;
        margin: 14px 0 12px;
        border: 1px solid var(--sw-border);
        border-radius: 16px;
        background: var(--sw-surface);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.12);
        animation: sw-enter 360ms ease both;
    }

    .sw-result-spam {
        border-color: color-mix(in srgb, var(--sw-danger) 50%%, var(--sw-border));
    }

    .sw-result-suspicious {
        border-color: color-mix(in srgb, var(--sw-warning) 52%%, var(--sw-border));
    }

    .sw-result-safe {
        border-color: color-mix(in srgb, var(--sw-safe) 42%%, var(--sw-border));
    }

    .sw-result-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
    }

    .sw-verdict-wrap {
        display: flex;
        align-items: center;
        gap: 14px;
        min-width: 0;
    }

    .sw-verdict-icon {
        display: grid;
        flex: 0 0 48px;
        width: 48px;
        height: 48px;
        place-items: center;
        border-radius: 14px;
        background: var(--sw-surface-raised);
        font-size: 1.35rem;
        font-weight: 800;
    }

    .sw-verdict-spam { color: var(--sw-danger-text); }
    .sw-verdict-suspicious { color: var(--sw-warning-text); }
    .sw-verdict-safe { color: var(--sw-safe-text); }

    .sw-verdict-title {
        margin: 3px 0 0;
        color: var(--sw-text);
        font-size: clamp(1.35rem, 3vw, 1.8rem);
        font-weight: 800;
        letter-spacing: -0.04em;
    }

    .sw-verdict-description {
        margin: 4px 0 0;
        color: var(--sw-muted);
        font-size: 0.88rem;
    }

    .sw-gauge {
        --sw-confidence: %(gauge)s%%;
        position: relative;
        display: grid;
        flex: 0 0 92px;
        width: 92px;
        height: 92px;
        place-items: center;
        border-radius: 50%%;
        background: conic-gradient(var(--sw-accent) var(--sw-confidence), var(--sw-track) 0);
    }

    .sw-gauge::before {
        position: absolute;
        width: 72px;
        height: 72px;
        border-radius: 50%%;
        background: var(--sw-surface);
        content: "";
    }

    .sw-gauge-value {
        position: relative;
        color: var(--sw-text);
        font-size: 1.1rem;
        font-weight: 750;
    }

    .sw-gauge-caption {
        margin-top: 4px;
        color: var(--sw-muted);
        font-size: 0.7rem;
        text-align: center;
    }

    .sw-result-grid {
        display: grid;
        grid-template-columns: minmax(0, 1.4fr) minmax(180px, 0.6fr);
        gap: 20px;
        margin-top: 22px;
    }

    .sw-section-label {
        margin: 0 0 8px;
        color: var(--sw-text);
        font-size: 0.88rem;
        font-weight: 700;
    }

    .sw-message-preview {
        padding: 14px 16px;
        border: 1px solid var(--sw-border);
        border-radius: 12px;
        background: var(--sw-background);
        color: var(--sw-text);
        font-size: 0.9rem;
        line-height: 1.75;
        overflow-wrap: anywhere;
        white-space: normal;
    }

    .sw-highlight {
        padding: 1px 3px;
        border-radius: 4px;
        color: inherit;
        font-weight: 700;
    }

    .sw-highlight-url { background: color-mix(in srgb, var(--sw-accent) 20%%, transparent); }
    .sw-highlight-urgency { background: color-mix(in srgb, var(--sw-warning) 26%%, transparent); }
    .sw-highlight-money { background: color-mix(in srgb, var(--sw-danger) 17%%, transparent); }
    .sw-highlight-caps { text-decoration: underline; text-decoration-color: var(--sw-warning); text-decoration-thickness: 2px; }

    .sw-recommendation {
        padding: 14px;
        border: 1px solid var(--sw-border);
        border-radius: 12px;
        background: var(--sw-surface-raised);
        color: var(--sw-text);
        font-size: 0.88rem;
        line-height: 1.6;
    }

    .sw-disclaimer {
        margin-top: 11px;
        color: var(--sw-muted);
        font-size: 0.74rem;
        line-height: 1.5;
    }

    .sw-empty-state {
        padding: 28px 20px;
        border: 1px dashed var(--sw-border);
        border-radius: 14px;
        background: var(--sw-surface);
        text-align: center;
    }

    .sw-empty-icon {
        display: inline-grid;
        width: 42px;
        height: 42px;
        place-items: center;
        border-radius: 14px;
        background: var(--sw-surface-raised);
        color: var(--sw-accent-hover);
        font-size: 1.2rem;
    }

    .sw-empty-state h3 {
        margin: 10px 0 4px;
        font-size: 1rem;
    }

    .sw-empty-state p {
        max-width: 460px;
        margin: 0 auto;
        color: var(--sw-muted);
        font-size: 0.86rem;
        line-height: 1.55;
    }

    .sw-actions-row {
        margin-top: 14px;
    }

    .sw-history-message {
        max-width: 100%%;
        overflow-wrap: anywhere;
        color: var(--sw-text);
    }

    @keyframes sw-enter {
        from { opacity: 0; transform: translateY(9px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (prefers-reduced-motion: reduce) {
        *,
        *::before,
        *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }

    @media (max-width: 700px) {
        .sw-hero { padding: 22px 18px; }
        .sw-result { padding: 18px 15px; }
        .sw-result-top { align-items: flex-start; }
        .sw-result-grid { grid-template-columns: 1fr; gap: 14px; }
        .sw-gauge { flex-basis: 76px; width: 76px; height: 76px; }
        .sw-gauge::before { width: 60px; height: 60px; }
        .sw-verdict-icon { flex-basis: 42px; width: 42px; height: 42px; }
    }
    """ % {**theme, "scheme": "light" if light_mode else "dark", "gauge": 0}
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
