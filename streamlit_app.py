"""Compact local Streamlit UI for authorized conversational assistance.

Uses the existing Phase 15 LiveSession and context pipeline unchanged.
"""
import hashlib
from html import escape

import streamlit as st

from app.core.live_session import LiveSession
from app.core.document_loader import extract_document, MAX_FILE_BYTES
from app.core.session_profile import SessionProfile, MAX_CONTEXT_CHARS

st.set_page_config(
    page_title="Conversation Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Static presentation only: calm indigo, teal and white. Native Streamlit
# controls remain accessible, and no session or audio behavior is changed.
st.markdown(
    """
    <style>
    :root {
        --ca-indigo: #5354b9;
        --ca-indigo-dark: #373887;
        --ca-teal: #087f75;
        --ca-ink: #1e293b;
        --ca-muted: #56667d;
        --ca-line: #dfe5f0;
        --ca-canvas: #f6f8fd;
        --ca-sidebar: #eef2ff;
        --ca-white: #fff;
        --ca-transcript: #ecf9f6;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(145deg, #f3f5ff 0%, #f8fbff 58%, #f4faf9 100%);
    }
    [data-testid="stHeader"] {
        background: rgba(248, 250, 255, 0.96);
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.5rem;
        padding-bottom: 1.25rem;
    }
    [data-testid="stSidebar"] {
        background: var(--ca-sidebar);
        border-right: 1px solid #dce3f4;
    }
    [data-testid="stSidebarContent"] {
        padding-top: 1rem;
    }
    [data-testid="stSidebar"] [data-testid="stHeading"] h2 {
        color: var(--ca-indigo-dark);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.90);
        border-radius: 12px;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details {
        border-color: #dce3f4;
        border-radius: 12px;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background: #f9faff;
        border-radius: 11px;
        color: var(--ca-indigo-dark);
    }
    [data-testid="stHeading"] h1 {
        font-size: 1.9rem;
        letter-spacing: -0.035em;
        color: var(--ca-indigo-dark);
        padding-bottom: 0.15rem;
    }
    [data-testid="stHeading"] h2 {
        font-size: 1.25rem;
        letter-spacing: -0.015em;
        color: var(--ca-indigo-dark);
    }

    /* Keyed panels: accent border and background, with readable text. */
    .st-key-live_transcript_panel {
        background: var(--ca-transcript);
        border: 1px solid #cde9e1;
        border-left: 4px solid #169e91;
        border-radius: 12px;
    }
    .st-key-answer_panel {
        background: var(--ca-white);
        border: 1px solid #dfe4f4;
        border-top: 4px solid var(--ca-indigo);
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(60, 74, 125, 0.07);
    }
    .st-key-answer_panel [data-testid="stMarkdownContainer"] {
        color: var(--ca-ink);
        line-height: 1.65;
    }
    .st-key-answer_panel [data-testid="stText"],
    .st-key-live_transcript_panel [data-testid="stText"] {
        color: var(--ca-ink);
    }
    .st-key-answer_panel [data-testid="stCaptionContainer"],
    .st-key-live_transcript_panel [data-testid="stCaptionContainer"] {
        color: var(--ca-muted);
    }
    .st-key-answer_panel [data-testid="stCodeBlock"] {
        border-radius: 9px;
        border: 1px solid #e5e8f2;
    }
    .st-key-answer_panel hr {
        border-color: #e1e6f2;
        margin-top: 0.8rem;
        margin-bottom: 0.8rem;
    }

    /* Color is supplementary: buttons keep labels, focus rings, and
       disabled states. Never style disabled buttons as active. */
    .st-key-start_session button:not(:disabled) {
        background: linear-gradient(115deg, #5655bb, #6962cf);
        border: 1px solid #5655bb;
        color: white;
        font-weight: 600;
        border-radius: 10px;
        transition: box-shadow 160ms ease;
    }
    .st-key-start_session button:not(:disabled):hover {
        box-shadow: 0 3px 12px rgba(83,84,185,.25);
        border-color: #4546a4;
        color: white;
    }
    .st-key-stop_session button:not(:disabled) {
        background: #bc334b;
        border-color: #bc334b;
        color: white;
        border-radius: 10px;
        font-weight: 600;
    }
    .st-key-stop_session button:not(:disabled):hover {
        background: #a52b41;
        border-color: #a52b41;
        color: white;
    }
    [data-testid="stFormSubmitButton"] button:not(:disabled) {
        background: #e9ecff;
        border-color: #cbd1f7;
        color: #3e3c9c;
        border-radius: 10px;
        font-weight: 600;
    }
    [data-testid="stFormSubmitButton"] button:not(:disabled):hover {
        background: #dde2ff;
        color: #373887;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] {
        border-radius: 10px;
    }

    /* Compact status badge; explicit text always identifies session state. */
    .ca-status {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        font-size: .84rem;
        font-weight: 600;
        line-height: 1.3;
        padding: .34rem .72rem;
        border-radius: 999px;
        border: 1px solid #dbe1f1;
        color: #4a5472;
        background: #edf0f9;
        margin: 0.1rem 0 0.15rem;
    }
    .ca-status-dot {
        width: .55rem;
        height: .55rem;
        border-radius: 50%;
        background: currentColor;
        flex: 0 0 auto;
    }
    .ca-status--listening {
        color: #076b5a;
        background: #e1f5ed;
        border-color: #bde6d7;
    }
    .ca-status--starting, .ca-status--stopping {
        color: #83510a;
        background: #fff2d7;
        border-color: #f1dba9;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

if "conversation_worker" not in st.session_state:
    st.session_state.conversation_worker = LiveSession()

worker = st.session_state.conversation_worker
ACTIVE = {"starting", "listening", "stopping"}
STATUS = {
    "idle": "Ready",
    "starting": "Connecting…",
    "listening": "Listening",
    "stopping": "Stopping…",
    "stopped": "Stopped",
    "error": "Session error",
}
OUTCOME = {
    "queued": "Queued",
    "thinking": "Generating answer…",
    "answered": "Answered",
    "skipped": "No answer needed",
    "failed": "Failed — ask again",
    "cancelled": "Stopped before answer completed",
}
STT_SOURCE = {
    "nova_final": "Nova-3 final",
    "nova_interim": "Nova-3 provisional",
    "flux": "Flux",
    "typed": "Typed",
}


def audio_label(source):
    return "System audio" if source == "system" else "Microphone"


def reset_audio_consent():
    # A newly chosen source needs its own explicit acknowledgment.
    st.session_state["conversation_consent"] = False


def context_document(label, prefix, active):
    """Parse the returned file on the main script run, not in a fragment callback."""
    upload_key = prefix + "_upload"
    text_key = prefix + "_text"
    error_key = prefix + "_error"
    signature_key = prefix + "_signature"
    st.session_state.setdefault(text_key, "")

    uploaded = st.file_uploader(
        f"Upload {label}", type=["pdf", "docx", "txt"],
        key=upload_key, disabled=active,
        help="PDF, DOCX or UTF-8 TXT. For this app, choose a file up to 5 MB.",
    )
    force = False
    if uploaded is not None:
        force = st.button(
            "Re-extract text", key=prefix + "_reextract",
            disabled=active, help="Replaces the text field with newly extracted text.",
        )

    if not active:
        if uploaded is None:
            if st.session_state.get(signature_key) is not None:
                st.session_state[text_key] = ""
                st.session_state[error_key] = ""
                st.session_state[signature_key] = None
        else:
            # Compare bytes rather than relying on a widget on_change event.
            # Do not re-extract unchanged uploads or overwrite manual edits.
            raw = uploaded.getvalue() if uploaded.size <= MAX_FILE_BYTES else None
            signature = (
                (uploaded.name, hashlib.sha256(raw).hexdigest())
                if raw is not None
                else (uploaded.name, uploaded.size, "oversize")
            )
            changed = st.session_state.get(signature_key) != signature
            if changed or force:
                st.session_state[signature_key] = signature
                st.session_state[text_key] = ""
                st.session_state[error_key] = ""
                try:
                    if raw is None:
                        raise ValueError("Use a file no larger than 5 MB, or paste relevant text.")
                    st.session_state[text_key] = extract_document(uploaded.name, raw)
                except ValueError as exc:
                    st.session_state[error_key] = str(exc)
                except ImportError:
                    st.session_state[error_key] = "Install pypdf and python-docx, or paste the text."
                except Exception:
                    st.session_state[error_key] = "Could not read this file. Paste its text instead."

    if st.session_state.get(error_key):
        st.warning(st.session_state[error_key])

    # Update widget state BEFORE creating the text area.
    text = st.text_area(
        f"{label} text (review or paste)", key=text_key,
        height=130, disabled=active, placeholder=f"Paste {label.lower()} details here",
    )
    loaded = bool(text.strip())
    if loaded:
        st.caption(f"✓ {len(text.strip()):,} characters ready")
    elif uploaded is not None:
        st.error(f"{label} uploaded, but no text is ready. Re-extract or paste text before starting.")
    return text, uploaded is None or loaded


def show_answer(turn):
    # The recognized question is plain text. Markdown is used only for the
    # generated answer, with Streamlit's default HTML escaping intact.
    st.caption("Question")
    st.text(turn["transcript"])
    st.divider()

    outcome = turn["outcome"]
    if outcome == "answered":
        st.markdown(turn["response"] or "")
        if turn.get("latency_ms") is not None:
            st.caption(f"Response time: {turn['latency_ms'] / 1000:.2f} s (estimated)")
        elif turn.get("request_elapsed_ms") is not None:
            st.caption(f"Response time: {turn['request_elapsed_ms'] / 1000:.2f} s")
    elif outcome in ("queued", "thinking"):
        st.info(OUTCOME[outcome])
    elif outcome in ("skipped", "cancelled"):
        st.caption(OUTCOME[outcome])
    else:
        st.warning("Couldn't generate an answer. Ask or correct the question.")

    # Diagnostics are available on demand rather than above the answer.
    flux = turn.get("flux_transcript")
    nova = turn.get("nova_transcript")
    if flux and nova and flux.strip() != nova.strip():
        with st.expander("Transcript details", expanded=False):
            st.caption(STT_SOURCE.get(turn.get("source"), turn.get("source", "")))
            st.caption("Flux")
            st.text(flux)
            st.caption("Nova-3")
            st.text(nova)


initial = worker.snapshot()
active_at_render = initial["status"] in ACTIVE

# All document widgets live on the main script in the sidebar. They are not
# recreated inside the fast fragment and parsing runs only when a file changes.
with st.sidebar:
    st.header("Session setup")
    st.caption("Optional reference documents")
    with st.expander("Resume", expanded=False):
        resume, resume_ready = context_document("Resume", "candidate_resume", active_at_render)
    with st.expander("Job description", expanded=False):
        jd, jd_ready = context_document("Job description", "target_jd", active_at_render)
    with st.expander("Additional context", expanded=False):
        projects = st.text_area(
            "Project notes", height=120,
            placeholder="Actual responsibilities, architecture and outcomes",
            key="candidate_projects", disabled=active_at_render,
        )
        topic = st.text_input(
            "Discussion topic", max_chars=500,
            placeholder="e.g. AI engineering",
            key="discussion_topic_hint", disabled=active_at_render,
        )
    profile = None
    profile_valid = resume_ready and jd_ready
    used_chars = sum(len(x.strip()) for x in (resume, jd, projects, topic))
    try:
        profile = SessionProfile(resume, jd, projects, topic)
    except ValueError as exc:
        profile_valid = False
        st.error(str(exc))
    if not resume_ready or not jd_ready:
        st.error("Review the uploaded document in its section before starting.")
    ready = []
    if resume.strip():
        ready.append("Resume")
    if jd.strip():
        ready.append("JD")
    if projects.strip() or topic.strip():
        ready.append("Context")
    st.caption((" · ".join(ready) + " ready") if ready else "No reference documents added")
    st.caption(f"{used_chars:,} / {MAX_CONTEXT_CHARS:,} characters")
    st.divider()
    st.caption(
        "Use only conversations you are authorized to process. Audio is sent to "
        "Deepgram; transcripts and reference text are sent to your configured LLM. "
        "Review uploads and remove confidential or personal details you do not "
        "want to share."
    )

st.title("Conversation Assistant")

# Keep all session-start controls in one compact row. Source, context and
# consent are immutable for the lifetime of the running background worker.
source_col, consent_col, action_col = st.columns([1.05, 1.9, 1], vertical_alignment="bottom")
with source_col:
    audio_source = st.selectbox(
        "Audio source",
        ["microphone", "system"],
        format_func=audio_label,
        key="audio_source", disabled=active_at_render,
        on_change=reset_audio_consent,
    )
with consent_col:
    permitted = st.checkbox(
        "I have permission to process this audio and reference text.",
        key="conversation_consent", disabled=active_at_render,
    )
with action_col:
    if active_at_render:
        if st.button(
            "Stop listening" if initial["status"] != "stopping" else "Stopping…",
            type="primary",
            disabled=initial["status"] == "stopping",
            use_container_width=True,
            key="stop_session",
        ):
            worker.stop()
            st.rerun()
    elif st.button(
        "Start listening", type="primary",
        disabled=not permitted or not profile_valid,
        use_container_width=True,
        key="start_session",
    ):
        if worker.start(profile, audio_source=audio_source):
            # A new session must follow the latest answer, not an old ID.
            st.session_state["review_turn"] = "latest"
        st.rerun()

if audio_source == "system":
    st.caption(
        "Windows playback: captures all audio on the default output device, "
        "including notifications; the microphone is not used."
    )

# Poll only while a session is active. There is no automatic idle refresh.
# A full rerun is needed only when the worker stops to unlock the sidebar.
@st.fragment(run_every=0.30 if active_at_render else None)
def dashboard():
    data = worker.snapshot()
    status = data["status"]
    active = status in ACTIVE
    if active != active_at_render:
        st.rerun()

    status_text = STATUS.get(status, status)
    if active:
        status_text += " · " + audio_label(data.get("audio_source", audio_source))
    if status == "error":
        st.error(status_text)
    else:
        variant = status if status in {"listening", "starting", "stopping"} else "idle"
        st.markdown(
            f'<span class="ca-status ca-status--{variant}" role="status">'
            f'<span class="ca-status-dot" aria-hidden="true"></span>'
            f'{escape(status_text)}</span>',
            unsafe_allow_html=True,
        )
    if data.get("notice"):
        st.warning(data["notice"])
    if data.get("error"):
        st.error(data["error"])
    if active and data.get("nova_available") is False:
        st.caption("Using Flux fallback")

    turns = data["turns"]
    # No repeated full history feed. The compact selector is both navigation
    # and a way to leave the current answer on screen while reviewing a turn.
    left, right = st.columns([1, 2.55], gap="medium")
    with left:
        st.subheader("Live transcript")
        with st.container(border=True, height=150, key="live_transcript_panel"):
            live = data.get("live") or ""
            stage = data.get("stage")
            if live and stage in ("speaking", "aligning"):
                st.text(live)
            elif status == "listening":
                st.caption("Listening for the next question…")
            else:
                st.caption("Start listening to transcribe speech.")

        st.subheader("History")
        # Acknowledgments stay in the worker history but don't displace
        # answers in the interface. Keep failed/cancelled turns for review.
        substantive = [t for t in turns if t["outcome"] != "skipped"]
        recent = substantive[-20:]
        lookup = {t["turn_id"]: t for t in recent}
        options = ["latest", *reversed(list(lookup))]
        if st.session_state.get("review_turn", "latest") not in options:
            st.session_state["review_turn"] = "latest"

        def label_for(value):
            if value == "latest":
                return "Latest answer"
            question = " ".join(lookup[value]["transcript"].split())
            return question[:65] + ("…" if len(question) > 65 else "")

        selected_id = st.selectbox(
            "Review a question", options, format_func=label_for,
            key="review_turn", label_visibility="collapsed",
        )
        selected = (
            substantive[-1] if selected_id == "latest" and substantive
            else lookup.get(selected_id)
        )

        with st.form("typed_question", clear_on_submit=True, border=False):
            entered = st.text_area(
                "Ask or correct a question", height=90, max_chars=4000,
                placeholder="Type a question…",
                disabled=status != "listening",
            )
            if st.form_submit_button(
                "Ask", disabled=status != "listening", use_container_width=True,
            ):
                if not worker.submit_text(entered):
                    st.warning("Enter a question while listening.")
                else:
                    # Don't mutate the already-rendered selector's key.
                    # Its default remains latest unless review was requested.
                    st.caption("Question submitted.")

    with right:
        st.subheader("Answer")
        # Large, readable answer area; long code/answers can scroll inside.
        with st.container(border=True, height=530, key="answer_panel"):
            if selected:
                show_answer(selected)
            else:
                st.caption("Answers will appear here.")

    summary = data.get("summary") or {}
    measured = summary.get("answered_turns_measured", 0)
    if measured:
        stats = summary.get("estimated_speech_end_to_answer", {})
        mean = stats.get("mean_ms")
        avg = f"{mean / 1000:.2f} s average" if mean is not None else "Average unavailable"
        within = summary.get("answers_within_3_seconds", 0)
        st.caption(f"Last session · {measured} measured · {avg} · {within}/{measured} within 3 s")


dashboard()
