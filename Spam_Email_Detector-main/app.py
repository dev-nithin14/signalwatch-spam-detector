from pathlib import Path
import json
import re
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "chosen_pipeline.joblib"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"
RESULTS_PATH = PROJECT_DIR / "reports" / "experiment_results.json"

st.set_page_config(
    page_title="SignalWatch | Message security",
    page_icon=":material/shield:",
    layout="wide",
)

CYBER_BACKGROUND = """
<style>
  .stApp {
    position: relative !important;
    isolation: isolate !important;
    background: #070a0e !important;
  }
  [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"],
  [data-testid="stSidebar"], [data-testid="stMainBlockContainer"] {
    background: transparent !important;
  }
  [data-testid="stAppViewContainer"] { position: relative; z-index: 1; }
  [data-testid="stHeader"] { position: relative; z-index: 2; }
  .swbg-shell {
    position: fixed; inset: 0; z-index: 0; overflow: hidden; pointer-events: none;
    background:
      radial-gradient(ellipse at 72% 34%, rgba(7, 173, 133, .12), transparent 37%),
      radial-gradient(ellipse at 17% 72%, rgba(236, 105, 48, .08), transparent 35%),
      radial-gradient(ellipse at 51% 108%, rgba(52, 90, 119, .12), transparent 48%),
      linear-gradient(135deg, #070a0e 0%, #0b1014 48%, #090c11 100%);
    perspective: 1000px;
  }
  .swbg-grid {
    position: absolute; inset: -38% -20% -35%; opacity: .22;
    background-image: linear-gradient(rgba(74, 227, 183, .11) 1px, transparent 1px),
      linear-gradient(90deg, rgba(74, 227, 183, .11) 1px, transparent 1px);
    background-size: 54px 54px;
    transform: perspective(620px) rotateX(62deg) rotateZ(-7deg) translateY(15%);
    transform-origin: center bottom; animation: swbg-grid-drift 24s linear infinite;
    mask-image: linear-gradient(to bottom, transparent 6%, #000 34%, #000 83%, transparent 100%);
  }
  .swbg-radar {
    position: absolute; width: min(58vw, 730px); aspect-ratio: 1; right: -13vw; top: 10vh;
    border: 1px solid rgba(82, 232, 191, .15); border-radius: 50%;
    transform: rotateX(61deg) rotateZ(-18deg); opacity: .5;
    box-shadow: 0 0 0 40px rgba(82,232,191,.018), 0 0 0 82px rgba(82,232,191,.014),
      0 0 0 126px rgba(82,232,191,.012), inset 0 0 70px rgba(52,215,175,.06);
  }
  .swbg-radar:before {
    content: ""; position: absolute; inset: 0; border-radius: inherit;
    background: conic-gradient(from 8deg, transparent 0 76%, rgba(60,239,190,.02) 82%, rgba(60,239,190,.34) 99%, transparent 100%);
    animation: swbg-spin 18s linear infinite;
  }
  .swbg-radar:after {
    content: ""; position: absolute; inset: 23%; border: 1px solid rgba(82,232,191,.14); border-radius: 50%;
    box-shadow: 0 0 0 46px rgba(82,232,191,.012), 0 0 0 92px rgba(82,232,191,.012);
  }
  .swbg-lock {
    position: absolute; left: 9%; top: 28%; width: 42px; height: 34px; border: 1px solid rgba(94,225,190,.34);
    border-radius: 8px; background: linear-gradient(145deg,rgba(34,73,67,.56),rgba(10,26,25,.72));
    box-shadow: 0 0 24px rgba(50,226,178,.12); transform-style: preserve-3d;
    animation: swbg-hover 8s ease-in-out infinite, swbg-tilt 12s ease-in-out infinite;
  }
  .swbg-lock:before {
    content: ""; position: absolute; width: 18px; height: 17px; left: 11px; top: -16px;
    border: 2px solid rgba(94,225,190,.48); border-bottom: 0; border-radius: 12px 12px 0 0;
  }
  .swbg-lock:after { content: ""; position: absolute; left: 18px; top: 12px; width: 5px; height: 10px;
    border-radius: 5px; background: #66e6c3; box-shadow: 0 0 9px #66e6c3; }
  .swbg-shield {
    position: absolute; right: 18%; bottom: 14%; width: 61px; height: 72px; display: grid; place-items: center;
    color: rgba(255,170,113,.62); font: 700 11px/1 sans-serif; letter-spacing: .15em;
    border: 1px solid rgba(255,160,96,.32); background: linear-gradient(145deg,rgba(100,50,31,.2),rgba(17,16,19,.25));
    clip-path: polygon(50% 0, 94% 18%, 87% 72%, 50% 100%, 13% 72%, 6% 18%);
    filter: drop-shadow(0 0 14px rgba(255,143,75,.28)); animation: swbg-hover 6s ease-in-out infinite reverse, swbg-glow 3.8s ease-in-out infinite;
  }
  .swbg-shield:before { content: ""; position: absolute; inset: 7px; border: 1px solid rgba(255,176,119,.28);
    clip-path: polygon(50% 0, 94% 18%, 87% 72%, 50% 100%, 13% 72%, 6% 18%); }
  .swbg-orbit {
    position: absolute; left: 48%; top: 48%; width: 210px; height: 76px; border: 1px solid rgba(116,153,174,.14);
    border-radius: 50%; transform-style: preserve-3d; transform: translate(-50%,-50%) rotateX(68deg) rotateZ(23deg);
    animation: swbg-orbit-a 22s linear infinite;
  }
  .swbg-orbit i { position: absolute; top: 50%; left: -4px; width: 7px; height: 7px; border-radius: 50%;
    background: #67ebca; box-shadow: 0 0 13px 3px rgba(67,235,194,.58); }
  .swbg-orbit-b { width: 270px; height: 98px; border-color: rgba(105,150,201,.11); animation: swbg-orbit-b 29s linear infinite reverse; }
  .swbg-orbit-b i { left: auto; right: -3px; width: 5px; height: 5px; background: #e59a5f; box-shadow: 0 0 12px 3px rgba(229,154,95,.45); }
  .swbg-beacon { position: absolute; left: 24%; bottom: 18%; width: 5px; height: 5px; border-radius: 50%;
    background: #ff8a67; box-shadow: 0 0 0 0 rgba(255,138,103,.5); animation: swbg-pulse 2.4s ease-out infinite; }
  .swbg-beacon.b2 { left: 77%; top: 29%; bottom: auto; animation-delay: 1.2s; background: #62e6c2; box-shadow: 0 0 0 0 rgba(98,230,194,.5); }
  .swbg-label { position: absolute; color: rgba(154,189,193,.28); font: 700 9px/1.4 ui-monospace,Consolas,monospace; letter-spacing: .18em; }
  .swbg-label.l1 { right: 7%; top: 29%; } .swbg-label.l2 { left: 7%; bottom: 13%; }
  @keyframes swbg-spin { to { transform: rotate(360deg); } }
  @keyframes swbg-grid-drift { to { background-position: 0 108px, 108px 0; } }
  @keyframes swbg-hover { 0%,100% { translate: 0 0; } 50% { translate: 0 -15px; } }
  @keyframes swbg-tilt { 0%,100% { rotate: y 0deg; } 50% { rotate: y 24deg; } }
  @keyframes swbg-orbit-a { to { rotate: 1 0 0 360deg; } }
  @keyframes swbg-orbit-b { to { rotate: 0 1 0 360deg; } }
  @keyframes swbg-glow { 50% { filter: drop-shadow(0 0 24px rgba(255,143,75,.44)); } }
  @keyframes swbg-pulse { 0% { box-shadow: 0 0 0 0 rgba(255,138,103,.5); } 100% { box-shadow: 0 0 0 22px rgba(255,138,103,0); } }
  @media (max-width: 700px) {
    .swbg-radar { width: 96vw; right: -43vw; top: 25vh; }
    .swbg-lock { left: 4%; top: 20%; scale: .8; }
    .swbg-shield { right: 7%; bottom: 10%; scale: .78; }
    .swbg-orbit { left: 52%; top: 57%; scale: .72; }
    .swbg-label { display: none; }
  }
  @media (prefers-reduced-motion: reduce) {
    .swbg-shell *, .swbg-shell:before, .swbg-shell:after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; }
  }
</style>
<div class="swbg-shell" aria-hidden="true">
  <div class="swbg-grid"></div><div class="swbg-radar"></div>
  <div class="swbg-orbit"><i></i></div><div class="swbg-orbit swbg-orbit-b"><i></i></div>
  <div class="swbg-lock"></div><div class="swbg-shield">SEC</div>
  <div class="swbg-beacon"></div><div class="swbg-beacon b2"></div>
  <div class="swbg-label l1">THREAT MONITOR // ACTIVE</div><div class="swbg-label l2">ENCRYPTION LAYER // ON</div>
</div>
"""
st.html(CYBER_BACKGROUND, width="stretch")


@st.cache_resource
def load_pipeline(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_experiment_results(results_path: str) -> dict:
    return json.loads(Path(results_path).read_text(encoding="utf-8"))


def use_example(message: str) -> None:
    st.session_state["message_input"] = message
    st.session_state["single_result"] = None


def fingerprint_signals(message: str) -> list[dict[str, object]]:
    """Find simple, readable patterns to explain a message beside the ML result."""
    checks = [
        ("Link check", r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|info|biz|co|io|ly|in|ru|xyz)\b", "link(s)"),
        ("Phone number", r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", "number(s)"),
        ("Money language", r"(?i)\b(?:cash|money|bank|refund|transfer|payment|fee|deposit|loan|account)\b|[$₹€£]", "match(es)"),
        ("Urgency language", r"(?i)\b(?:urgent|immediately|now|today|expires?|limited time|act fast|act now|final notice|don't delay|do not delay)\b", "phrase(s)"),
        ("Prize & reward bait", r"(?i)\b(?:prize|winner|won|claim|free|gift|reward|bonus|lottery|congratulations)\b", "match(es)"),
    ]
    signals: list[dict[str, object]] = []
    for label, pattern, unit in checks:
        count = len(re.findall(pattern, message))
        signals.append({"label": label, "count": count, "unit": unit, "active": count > 0})

    exclamations = message.count("!")
    letters = [character for character in message if character.isalpha()]
    uppercase_ratio = sum(character.isupper() for character in letters) / max(1, len(letters))
    unusual = exclamations >= 3 or (len(letters) >= 12 and uppercase_ratio >= 0.55)
    punctuation_detail = (
        f"{exclamations} exclamation marks" if exclamations >= 3
        else "high uppercase use" if unusual
        else "no unusual pattern"
    )
    signals.append({
        "label": "Punctuation & caps",
        "count": 1 if unusual else 0,
        "unit": punctuation_detail,
        "active": unusual,
    })
    return signals


def fingerprint_panel(message: str, is_spam: bool) -> str:
    """Build a CSS-only 3D signal panel; user message text is never interpolated."""
    signals = fingerprint_signals(message)
    active_count = sum(bool(signal["active"]) for signal in signals)
    cards = []
    positions = ["nw", "w", "sw", "ne", "e", "se"]
    for index, (signal, position) in enumerate(zip(signals, positions, strict=True), start=1):
        active = bool(signal["active"])
        detail = (
            f"{signal['count']} {signal['unit']}"
            if signal["label"] != "Punctuation & caps"
            else str(signal["unit"])
        )
        state = "DETECTED" if active else "CLEAR"
        cards.append(
            f'<div class="swfp-node {position} {"hot" if active else "clear"}" style="--delay:{index * 90}ms">'
            f'<div class="swfp-node-top"><span class="swfp-index">0{index}</span>'
            f'<span class="swfp-state">{state}</span></div>'
            f'<strong>{signal["label"]}</strong><small>{detail}</small></div>'
        )
    verdict = "SPAM SIGNALS FOUND" if is_spam else "MESSAGE CHECK COMPLETE"
    return f"""
<div class="swfp-wrap" role="img" aria-label="Animated message fingerprint showing {active_count} of six transparent text indicators">
  <style>
    .swfp-wrap {{ --swfp-cyan:#56f0dc; --swfp-blue:#65a7ff; --swfp-ink:#e9f6ff; --swfp-dim:#91a9bd;
      position:relative; overflow:hidden; min-height:440px; border:1px solid rgba(86,240,220,.24);
      border-radius:24px; padding:26px; color:var(--swfp-ink); background:
      radial-gradient(ellipse at 50% 50%,rgba(39,143,160,.18),transparent 39%),
      linear-gradient(135deg,#0b1b2c 0%,#0a1322 52%,#11172c 100%);
      box-shadow:0 24px 70px rgba(0,0,0,.25),inset 0 1px rgba(255,255,255,.06); font-family:inherit; isolation:isolate; }}
    .swfp-wrap:before {{ content:""; position:absolute; inset:-20% -40%; pointer-events:none; opacity:.2;
      background:repeating-linear-gradient(0deg,transparent 0 38px,rgba(109,197,255,.12) 39px,transparent 40px);
      transform:perspective(500px) rotateX(58deg) translateY(22%); transform-origin:center bottom;
      animation:swfp-grid 9s linear infinite; }}
    .swfp-head {{ position:relative; z-index:2; display:flex; align-items:flex-start; justify-content:space-between; gap:12px; }}
    .swfp-eyebrow {{ color:var(--swfp-cyan); font-size:11px; letter-spacing:.18em; font-weight:800; }}
    .swfp-head h3 {{ margin:5px 0 0; font-size:20px; letter-spacing:-.02em; color:var(--swfp-ink); }}
    .swfp-verdict {{ border:1px solid rgba(86,240,220,.35); background:rgba(86,240,220,.08); color:var(--swfp-cyan);
      border-radius:999px; padding:7px 11px; font-size:10px; letter-spacing:.1em; font-weight:800; white-space:nowrap; }}
    .swfp-verdict.alert {{ border-color:rgba(255,157,112,.42); background:rgba(255,122,89,.1); color:#ffb08e; }}
    .swfp-scene {{ position:relative; z-index:1; height:330px; max-width:940px; margin:12px auto 0; perspective:1100px; }}
    .swfp-core {{ position:absolute; left:50%; top:50%; width:154px; height:154px; margin:-77px 0 0 -77px; display:grid; place-items:center;
      border:1px solid rgba(86,240,220,.5); border-radius:50%; background:radial-gradient(circle at 35% 27%,#24465c,#0c1b2c 60%,#081321);
      box-shadow:0 0 20px rgba(86,240,220,.34),0 0 72px rgba(48,181,205,.18),inset -12px -14px 25px rgba(0,0,0,.55),inset 8px 8px 20px rgba(174,255,255,.12);
      transform-style:preserve-3d; animation:swfp-float 4s ease-in-out infinite; }}
    .swfp-core:before,.swfp-core:after {{ content:""; position:absolute; inset:-17px; border:1px solid rgba(86,240,220,.35); border-radius:50%; transform:rotateX(68deg) rotateZ(-24deg); animation:swfp-orbit 12s linear infinite; }}
    .swfp-core:after {{ inset:-31px; border-color:rgba(101,167,255,.23); transform:rotateX(72deg) rotateZ(38deg); animation-duration:17s; animation-direction:reverse; }}
    .swfp-core-inner {{ text-align:center; transform:translateZ(28px); }}
    .swfp-core-symbol {{ display:block; font-size:34px; line-height:1; color:var(--swfp-cyan); text-shadow:0 0 20px rgba(86,240,220,.8); }}
    .swfp-core-inner strong {{ display:block; margin-top:9px; font-size:11px; letter-spacing:.14em; }}
    .swfp-core-inner small {{ display:block; margin-top:5px; color:var(--swfp-dim); font-size:10px; }}
    .swfp-node {{ position:absolute; z-index:2; width:218px; padding:12px 14px; border:1px solid rgba(137,178,213,.18); border-radius:15px;
      background:linear-gradient(145deg,rgba(26,48,70,.94),rgba(14,27,44,.94)); box-shadow:0 14px 32px rgba(0,0,0,.3);
      transform:rotateY(var(--tilt,0deg)) rotateX(3deg) translateZ(18px); animation:swfp-enter .65s both; animation-delay:var(--delay); }}
    .swfp-node.hot {{ border-color:rgba(255,154,112,.4); box-shadow:0 0 22px rgba(255,119,89,.1),0 14px 32px rgba(0,0,0,.3); }}
    .swfp-node.nw {{ left:1%; top:8%; --tilt:8deg; }} .swfp-node.w {{ left:0; top:42%; --tilt:8deg; }} .swfp-node.sw {{ left:1%; bottom:7%; --tilt:8deg; }}
    .swfp-node.ne {{ right:1%; top:8%; --tilt:-8deg; }} .swfp-node.e {{ right:0; top:42%; --tilt:-8deg; }} .swfp-node.se {{ right:1%; bottom:7%; --tilt:-8deg; }}
    .swfp-node-top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
    .swfp-index {{ color:#7892aa; font-size:9px; font-weight:800; letter-spacing:.12em; }}
    .swfp-state {{ color:#8ca5bb; font-size:8px; font-weight:800; letter-spacing:.12em; }} .hot .swfp-state {{ color:#ffad8c; }}
    .swfp-node strong {{ display:block; font-size:13px; }} .swfp-node small {{ display:block; margin-top:3px; color:var(--swfp-dim); font-size:11px; }}
    .swfp-foot {{ position:relative; z-index:2; text-align:center; color:#9bb0c4; font-size:11px; }}
    @keyframes swfp-orbit {{ to {{ transform:rotateX(68deg) rotateZ(336deg); }} }}
    @keyframes swfp-float {{ 0%,100% {{ transform:translateY(0) rotateX(0deg); }} 50% {{ transform:translateY(-7px) rotateX(3deg); }} }}
    @keyframes swfp-grid {{ to {{ background-position-y:40px; }} }}
    @keyframes swfp-enter {{ from {{ opacity:0; transform:translateY(10px) rotateY(var(--tilt,0deg)) translateZ(0); }} to {{ opacity:1; }} }}
    @media(max-width:760px) {{ .swfp-wrap {{ min-height:0; padding:20px; }} .swfp-head {{ flex-direction:column; }} .swfp-scene {{ height:auto; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin-top:22px; }}
      .swfp-core {{ position:relative; grid-column:1/-1; left:auto; top:auto; margin:8px auto 24px; }} .swfp-node {{ position:relative; inset:auto!important; width:auto; min-width:0; transform:none; }} .swfp-foot {{ margin-top:16px; }} }}
    @media(max-width:420px) {{ .swfp-scene {{ grid-template-columns:1fr; }} .swfp-core {{ grid-column:auto; }} .swfp-verdict {{ white-space:normal; }} }}
    @media(prefers-reduced-motion:reduce) {{ .swfp-wrap *, .swfp-wrap:before {{ animation-duration:.01ms!important; animation-iteration-count:1!important; scroll-behavior:auto!important; }} }}
  </style>
  <div class="swfp-head"><div><div class="swfp-eyebrow">LIVE MESSAGE FINGERPRINT</div><h3>Six transparent signal checks</h3></div>
    <span class="swfp-verdict {"alert" if is_spam else ""}">{verdict}</span></div>
  <div class="swfp-scene"><div class="swfp-core"><div class="swfp-core-inner"><span class="swfp-core-symbol">◈</span>
    <strong>SCAN COMPLETE</strong><small>{active_count} of 6 indicators active</small></div></div>{''.join(cards)}</div>
  <div class="swfp-foot">Rule-based indicators are an explainable visual aid. They do not change the SVM prediction.</div>
</div>"""


def explain_message(pipeline, message: str, is_spam: bool) -> pd.DataFrame:
    """Return message terms that most moved the linear SVM toward its result."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    vector = vectorizer.transform([message])
    weights = classifier.coef_[0]
    contributions = vector.multiply(weights).toarray()[0]
    terms = vectorizer.get_feature_names_out()

    if is_spam:
        indices = [i for i, score in enumerate(contributions) if score > 0]
        indices.sort(key=lambda i: contributions[i], reverse=True)
        direction = "Spam signal"
    else:
        indices = [i for i, score in enumerate(contributions) if score < 0]
        indices.sort(key=lambda i: contributions[i])
        direction = "Ham signal"

    rows = [
        {"Message feature": terms[i], "Signal": direction, "Contribution": round(float(abs(contributions[i])), 4)}
        for i in indices[:6]
    ]
    return pd.DataFrame(rows, columns=["Message feature", "Signal", "Contribution"])


def save_scan(message: str, is_spam: bool) -> None:
    history = st.session_state.setdefault("scan_history", [])
    history.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Message": message.strip().replace("\n", " ")[:72],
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
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
selected_model = metadata.get("selected_model", "Linear SVM")
results_by_name = {result["model"]: result for result in experiment["results"]}
selected_result = results_by_name.get(selected_model, results_by_name.get("Linear SVM", {}))
dataset_summary = experiment["dataset_summary"]

st.markdown(":blue-badge[:material/shield: LOCAL MESSAGE SECURITY]")
st.title("SignalWatch", icon=":material/radar:")
st.write("A machine-learning message scanner that spots common spam signals and explains its prediction.")

header_metrics = st.columns(3)
header_metrics[0].metric("Selected model", selected_model, border=True)
header_metrics[1].metric("Held-out accuracy", f"{selected_result.get('accuracy', 0):.2%}", border=True)
header_metrics[2].metric("Messages used", f"{dataset_summary['rows_retained']:,}", border=True)

scanner_tab, model_tab, dataset_tab = st.tabs(
    ["Message scanner", "Model performance", "Dataset & method"]
)

with scanner_tab:
    st.header("Scan a message", icon=":material/travel_explore:")
    st.caption("Your text is analyzed locally by the saved model; it is not sent to an external service.")
    scan_mode = st.segmented_control(
        "Choose scan mode",
        options=["Single message", "Batch scan"],
        default="Single message",
        key="scan_mode",
    )

    if scan_mode == "Single message":
        with st.container(border=True):
            with st.form("message_form", border=False):
                message = st.text_area(
                    "Message to analyze",
                    height=140,
                    placeholder="Paste a suspicious SMS or email message here…",
                    key="message_input",
                )
                submitted = st.form_submit_button(
                    "Run security scan",
                    type="primary",
                    icon=":material/search:",
                    width="stretch",
                )

        if submitted:
            if not message.strip():
                st.warning("Enter a message before scanning it.", icon=":material/info:")
            else:
                prediction = int(pipeline.predict([message])[0])
                is_spam = prediction == 1
                st.session_state["single_result"] = {
                    "message": message.strip(),
                    "is_spam": is_spam,
                    "evidence": explain_message(pipeline, message, is_spam),
                }
                save_scan(message, is_spam)

        result = st.session_state.get("single_result")
        if result:
            st.subheader("Scan result")
            st.html(fingerprint_panel(result["message"], result["is_spam"]), width="stretch")
            st.caption("The fingerprint checks visible text patterns; the Linear SVM makes the actual classification.")
            outcome_columns = st.columns([1, 2], vertical_alignment="top")
            with outcome_columns[0]:
                if result["is_spam"]:
                    st.error("Potential spam", icon=":material/gpp_bad:")
                    st.caption("Pause before opening links or sharing personal information.")
                else:
                    st.success("Likely ham", icon=":material/verified_user:")
                    st.caption("The model did not find strong spam signals in this text.")
            with outcome_columns[1]:
                with st.container(border=True):
                    st.markdown("**Why the model flagged it**" if result["is_spam"] else "**Signals in this message**")
                    if result["evidence"].empty:
                        st.caption("No known weighted terms were found. The model used its overall learned pattern.")
                    else:
                        st.dataframe(
                            result["evidence"],
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "Contribution": st.column_config.ProgressColumn(
                                    "Signal strength", min_value=0, max_value=max(0.01, float(result["evidence"]["Contribution"].max()))
                                )
                            },
                            alt="Message terms with the strongest model contribution to this classification",
                        )
                    st.caption("These are influential words or phrases, not proof of a message’s intent.")

        st.subheader("Try a sample")
        spam_example = "Congratulations! You won a prize. Click here to claim it now."
        ham_example = "Hi, are we still meeting tomorrow at 5 PM? Let me know."
        sample_columns = st.columns(2)
        with sample_columns[0]:
            with st.container(border=True):
                st.badge("SPAM EXAMPLE", icon=":material/report:", color="red")
                st.code(spam_example, language=None)
                st.button("Load spam sample", key="load_spam", on_click=use_example, args=(spam_example,), width="stretch")
        with sample_columns[1]:
            with st.container(border=True):
                st.badge("HAM EXAMPLE", icon=":material/chat_bubble:", color="green")
                st.code(ham_example, language=None)
                st.button("Load ham sample", key="load_ham", on_click=use_example, args=(ham_example,), width="stretch")

    else:
        st.write("Paste one message per line to scan several at once.")
        with st.form("batch_form", border=False):
            batch_text = st.text_area(
                "Messages to scan",
                height=200,
                placeholder="Free entry now, claim your prize!\nAre we still meeting tomorrow?",
                key="batch_input",
            )
            batch_submit = st.form_submit_button(
                "Scan all messages", type="primary", icon=":material/playlist_add_check:", width="stretch"
            )
        if batch_submit:
            messages = [line.strip() for line in batch_text.splitlines() if line.strip()]
            if not messages:
                st.warning("Paste at least one non-empty message.")
            else:
                predictions = pipeline.predict(messages)
                st.session_state["batch_results"] = pd.DataFrame(
                    {"Message": messages, "Prediction": ["Spam" if int(value) == 1 else "Ham" for value in predictions]}
                )
        batch_results = st.session_state.get("batch_results")
        if batch_results is not None:
            spam_count = int((batch_results["Prediction"] == "Spam").sum())
            ham_count = len(batch_results) - spam_count
            batch_metrics = st.columns(3)
            batch_metrics[0].metric("Messages scanned", len(batch_results), border=True)
            batch_metrics[1].metric("Potential spam", spam_count, border=True)
            batch_metrics[2].metric("Likely ham", ham_count, border=True)
            st.dataframe(batch_results, hide_index=True, width="stretch", alt="Batch spam scan results")
            st.download_button(
                "Download scan results",
                data=batch_results.to_csv(index=False).encode("utf-8"),
                file_name="signalwatch_scan_results.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    history = st.session_state.get("scan_history", [])
    if history:
        st.subheader("Recent scans", icon=":material/history:")
        st.caption("Kept only in this browser session; clearing or closing the session removes this list.")
        st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch", alt="Recent message scan results")

    with st.expander("Quick safety checklist", icon=":material/security:"):
        st.markdown(
            "- Be wary of urgent requests for money, passwords, or verification codes.\n"
            "- Check the sender and destination URL before opening links.\n"
            "- A model prediction is a clue, not a guarantee; verify important messages independently."
        )

with model_tab:
    st.header("Model performance", icon=":material/monitoring:")
    st.caption("Held-out test-set results from the UCI SMS Spam Collection. All models used the same split.")
    ordered_models = [
        "Logistic Regression (existing approach)",
        "Multinomial Naive Bayes",
        "Linear SVM",
    ]
    comparison_rows = [results_by_name[name] for name in ordered_models if name in results_by_name]
    if len(comparison_rows) != len(ordered_models):
        st.error("The saved experiment report is missing one or more model results.")
    else:
        display_names = {
            "Logistic Regression (existing approach)": "Logistic Regression",
            "Multinomial Naive Bayes": "Multinomial Naive Bayes",
            "Linear SVM": "Linear SVM",
        }
        comparison = pd.DataFrame(
            [
                {
                    "Model": display_names[result["model"]],
                    "Accuracy (%)": round(result["accuracy"] * 100, 2),
                    "Spam precision (%)": round(result["spam_precision"] * 100, 2),
                    "Spam recall (%)": round(result["spam_recall"] * 100, 2),
                    "Spam F1 (%)": round(result["spam_f1"] * 100, 2),
                }
                for result in comparison_rows
            ]
        )
        svm = results_by_name["Linear SVM"]
        kpis = st.columns(3)
        kpis[0].metric("Top accuracy", f"{svm['accuracy']:.2%}", "Linear SVM", border=True)
        kpis[1].metric("Spam recall", f"{svm['spam_recall']:.2%}", "114 of 128 spam caught", border=True)
        kpis[2].metric("Spam F1", f"{svm['spam_f1']:.2%}", "Best of the three", border=True)

        display_table = comparison.copy()
        for column in ["Accuracy (%)", "Spam precision (%)", "Spam recall (%)", "Spam F1 (%)"]:
            display_table[column.replace(" (%)", "")] = display_table.pop(column).map(lambda value: f"{value:.2f}%")
        st.dataframe(display_table, hide_index=True, width="stretch", alt="Held-out test metrics for the three compared spam classifiers")

        chart = comparison.rename(
            columns={"Accuracy (%)": "Accuracy", "Spam F1 (%)": "Spam F1"}
        )[["Model", "Accuracy", "Spam F1"]]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": chart},
                "xAxis": {"type": "value", "min": 0, "max": 100, "name": "Score (%)", "axisLabel": {"formatter": "{value}%"}},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {"type": "bar", "name": "Accuracy", "encode": {"x": "Accuracy", "y": "Model"}},
                    {"type": "bar", "name": "Spam F1", "encode": {"x": "Spam F1", "y": "Model"}},
                ],
            },
            height=310,
            alt="Linear SVM leads the three models in held-out accuracy and spam F1",
        )
        st.caption("The original notebook reported training accuracy only, so its old test accuracy is unknown.")

with dataset_tab:
    st.header("Dataset & method", icon=":material/database:")
    dataset_columns = st.columns(3)
    dataset_columns[0].metric("Original UCI messages", f"{dataset_summary['rows_loaded']:,}", border=True)
    dataset_columns[1].metric("Retained after cleaning", f"{dataset_summary['rows_retained']:,}", border=True)
    dataset_columns[2].metric("Duplicates removed", f"{dataset_summary['duplicate_rows_removed']:,}", border=True)
    class_counts = dataset_summary["class_counts"]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "legend": {"bottom": 0},
            "series": [
                {
                    "type": "pie",
                    "radius": ["48%", "76%"],
                    "itemStyle": {"borderRadius": 8, "borderColor": "#0b1424", "borderWidth": 3},
                    "label": {"formatter": "{b}: {c}"},
                    "data": [
                        {"name": "Ham", "value": class_counts["ham"]},
                        {"name": "Spam", "value": class_counts["spam"]},
                    ],
                }
            ],
        },
        height=320,
        alt="UCI dataset class balance: ham and spam message counts",
    )
    st.markdown("**Source:** UCI SMS Spam Collection, DOI 10.24432/C5CC84, CC BY 4.0.")
    st.write(
        "The experiment removed duplicate messages, kept spam as the positive class, and used a reproducible stratified 80/20 split. "
        "TF-IDF is fitted inside each training pipeline. The held-out test split is used only for final metrics."
    )
    st.caption("This historical SMS corpus does not represent every modern email, language, or spam campaign.")
