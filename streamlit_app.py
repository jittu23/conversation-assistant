"""Compact local Streamlit UI for authorized conversational assistance.

Separate answer and transcript workspaces; same local session and audio capture.
"""
import hashlib
from html import escape

import streamlit as st

from app.core.live_session import LiveSession
from app.core.llm_failover import groq_key_configured
from app.core.document_loader import extract_document, MAX_FILE_BYTES
from app.core.session_profile import SessionProfile, MAX_CONTEXT_CHARS
from app.core.speech_vocabulary import suggest_terms, validate_terms, MAX_TERMS, MAX_TERM_BYTES
from app.core.knowledge_index import (
    KnowledgeDocument, KnowledgeIndex, MAX_DOCUMENTS, MAX_CORPUS_CHARS,
)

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
        min-height: 300px;
    }
    .st-key-answer_panel [data-testid="stMarkdownContainer"] {
        color: var(--ca-ink);
        font-size: 1.08rem;
        line-height: 1.72;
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
    .ca-status--starting, .ca-status--reconnecting, .ca-status--stopping {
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
ACTIVE = {"starting", "listening", "reconnecting", "stopping"}
STATUS = {
    "idle": "Ready",
    "starting": "Connecting…",
    "listening": "Listening",
    "reconnecting": "Reconnecting…",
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
    "merged": "Joined speech fragments",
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


def knowledge_setup(active):
    """Explicit index build, never during a live session or fragment refresh."""
    state = st.session_state
    uploaded = st.file_uploader(
        "Knowledge documents", type=["pdf", "docx", "txt"],
        accept_multiple_files=True, key="knowledge_uploads", disabled=active,
        help=f"Up to {MAX_DOCUMENTS} files, 5 MB each. Use permitted documents without confidential details.",
    ) or []
    pasted = st.text_area(
        "Knowledge notes (optional)", key="knowledge_paste",
        height=100, max_chars=MAX_CORPUS_CHARS, disabled=active,
        placeholder="Technical notes, architecture, documentation…",
    ).strip()
    semantic = st.checkbox(
        "Enable semantic search (local embeddings)", key="knowledge_semantic",
        disabled=active, help="Optional: install fastembed first. Model weights download at index build time.",
    )
    index = state.get("_knowledge_index")
    if active:
        if index:
            st.caption(f"{index.document_count} documents · {len(index.chunks)} chunks · {index.mode}")
        return index, True

    if not uploaded and not pasted:
        state.pop("_knowledge_index", None)
        state.pop("_knowledge_signature", None)
        state.pop("_knowledge_error", None)
        state.pop("_knowledge_draft", None)
        st.caption("No knowledge documents added.")
        return None, True

    if len(uploaded) + bool(pasted) > MAX_DOCUMENTS or any(
        f.size > MAX_FILE_BYTES for f in uploaded
    ):
        state.pop("_knowledge_index", None)
        state.pop("_knowledge_signature", None)
        st.error(f"Use up to {MAX_DOCUMENTS} sources (including pasted notes), 5 MB per file.")
        return None, False

    raw_files = [(f.name, f.getvalue()) for f in uploaded]
    signature = (
        tuple((name, hashlib.sha256(raw).hexdigest()) for name, raw in raw_files),
        hashlib.sha256(pasted.encode("utf-8")).hexdigest(),
        semantic,
    )
    if state.get("_knowledge_signature") != signature:
        state.pop("_knowledge_index", None)
        # Keep the current draft signature separately from a successfully built index.
        if state.get("_knowledge_draft") != signature:
            state.pop("_knowledge_error", None)
            state["_knowledge_draft"] = signature
            state["conversation_consent"] = False
        index = None

    if st.button("Build knowledge index", key="build_knowledge", use_container_width=True):
        state.pop("_knowledge_index", None)
        state.pop("_knowledge_signature", None)
        state.pop("_knowledge_error", None)
        index = None
        try:
            with st.spinner("Extracting and indexing documents locally…"):
                documents = []
                total = len(pasted)
                for name, raw in raw_files:
                    content = extract_document(name, raw)
                    total += len(content)
                    if total > MAX_CORPUS_CHARS:
                        raise ValueError(f"Combined knowledge text exceeds {MAX_CORPUS_CHARS:,} characters.")
                    documents.append(KnowledgeDocument(name, content))
                if pasted:
                    documents.append(KnowledgeDocument("Pasted notes", pasted))
                index = KnowledgeIndex(documents, semantic=semantic)
            state["_knowledge_index"] = index
            state["_knowledge_signature"] = signature
        except ImportError:
            state["_knowledge_error"] = (
                "Missing optional dependency. For semantic search install fastembed, "
                "or turn semantic search off. PDF/DOCX extraction needs pypdf/python-docx."
            )
        except ValueError as exc:
            state["_knowledge_error"] = str(exc)
        except Exception:
            state["_knowledge_error"] = (
                "Could not build the index. Check the file types or network access "
                "for the first embedding-model download. Try without semantic search."
            )

    if index is not None:
        st.success(f"Ready · {index.document_count} documents · {len(index.chunks)} chunks")
        st.caption("Hybrid search" if index.mode == "hybrid" else "Keyword search (BM25)")
        st.caption(f"{index.total_chars:,} characters indexed in memory.")
        st.caption("Only retrieved excerpts, not the full knowledge base, are sent to the LLM.")
        return index, True

    if state.get("_knowledge_error"):
        st.error(state["_knowledge_error"])
    else:
        st.info("Build the index before starting, or remove the knowledge documents.")
    return None, False


def vocabulary_setup(profile, index, active):
    state = st.session_state
    enabled = st.checkbox(
        "Use speech vocabulary hints", key="vocabulary_enabled", disabled=active,
        help="Suggest terms from the current reference documents without a fixed industry glossary. Review before sending to Deepgram.",
    )
    if not enabled:
        if not active and state.pop("_approved_vocab_signature", None) is not None:
            state["conversation_consent"] = False
        return (), True
    # Rebuild only when inputs change or the user requests regeneration.
    # The actual approved list is editable, never silently expanded while live.
    source = (profile, index)
    refresh = st.button(
        "Regenerate suggestions", key="refresh_vocabulary", disabled=active,
    )
    if not active and (refresh or state.get("_vocabulary_source") != source):
        state["_vocabulary_source"] = source
        state["vocabulary_text"] = "\n".join(suggest_terms(profile, index))
        state["conversation_consent"] = False
    text = st.text_area(
        "Review terms sent to Deepgram (one per line)",
        key="vocabulary_text", height=150, max_chars=2000, disabled=active,
        placeholder="One technical term or project name per line",
    )
    st.caption(f"Up to {MAX_TERMS} short terms, {MAX_TERM_BYTES} combined bytes. Remove private names and confidential terms.")
    try:
        terms = validate_terms(text.splitlines())
    except ValueError as exc:
        st.error(str(exc))
        return (), False
    if not active and terms != state.get("_approved_vocab_signature"):
        state["_approved_vocab_signature"] = terms
        state["conversation_consent"] = False
    if terms:
        st.caption(f"{len(terms)} reviewed hints ready. Hints guide recognition but cannot guarantee the exact spoken words.")
    else:
        st.caption("No hints selected. The normal speech recognition pipeline will be used.")
    return terms, True


def show_transcript_details(turn):
    """Show recognition and retrieval diagnostics, not the answer itself."""
    st.text(turn["transcript"])
    st.caption(OUTCOME.get(turn["outcome"], turn["outcome"]))
    if turn.get("llm_provider"):
        provider_line = f"LLM: {turn['llm_provider']}"
        if turn.get("llm_model"):
            provider_line += f" · {turn['llm_model']}"
        if turn.get("fallback_used"):
            provider_line += f" · fallback ({turn.get('fallback_reason') or 'recovery'})"
        st.caption(provider_line)
    if turn.get("error_type") and turn.get("outcome") == "failed":
        st.caption(f"Failure: {turn['error_type']}")
    if turn.get("latency_ms") is not None:
        st.caption(f"Response time: {turn['latency_ms'] / 1000:.2f} s (estimated)")
    elif turn.get("request_elapsed_ms") is not None:
        st.caption(f"Request time: {turn['request_elapsed_ms'] / 1000:.2f} s")
    sources = turn.get("retrieved_sources") or []
    if sources and turn["outcome"] == "answered":
        with st.expander("Retrieved references", expanded=False):
            st.caption("Passages supplied to the model, not a verified citation list.")
            for source in sources:
                st.text(f"[{source['id']}] {source['source']} · chunk {source['chunk']}")
            if turn.get("retrieval_ms") is not None:
                st.caption(f"Local retrieval: {turn['retrieval_ms']:.0f} ms")
    flux = turn.get("flux_transcript")
    nova = turn.get("nova_transcript")
    if flux or nova:
        with st.expander("Recognition details", expanded=False):
            st.caption(STT_SOURCE.get(turn.get("source"), turn.get("source", "")))
            if flux:
                st.caption("Flux")
                st.text(flux)
            if nova:
                st.caption("Nova-3 / aligned")
                st.text(nova)
            candidates = turn.get("contextual_candidates") or []
            if candidates:
                st.caption("Possible terms (reviewed vocabulary; not verified corrections)")
                for item in candidates:
                    st.text(f"{item['term']} | Flux: {item['flux_span']} | Nova: {item['nova_span']}")
                if turn.get("interpretation_ms") is not None:
                    st.caption(f"Local matching: {turn['interpretation_ms']:.1f} ms")


def answer_workspace(data):
    # Keep the last completed answer visible until a newer answer is
    # available. A skipped acknowledgement must not clear the answer.
    turns = data["turns"]
    completed = [t for t in turns if t.get("outcome") == "answered" and t.get("response")]
    latest = completed[-1] if completed else None
    substantive = [t for t in turns if t.get("outcome") != "skipped"]
    current = substantive[-1] if substantive else None
    if current and current.get("outcome") in ("queued", "thinking"):
        st.caption("Generating the next answer…")
    elif current and current.get("outcome") == "failed":
        st.warning("The latest request failed. Review it in Transcript.")
    with st.container(border=True, key="answer_panel"):
        if latest:
            st.markdown(latest["response"])
        else:
            st.caption("Answers will appear here when a question is understood.")
    if len(completed) > 1:
        with st.expander("Previous answers", expanded=False):
            for i, turn in enumerate(reversed(completed[:-1][-10:])):
                if i:
                    st.divider()
                st.markdown(turn["response"])


def transcript_workspace(data):
    status = data["status"]
    turns = data["turns"]
    st.subheader("Live transcript")
    with st.container(border=True, height=200, key="live_transcript_panel"):
        pending = data.get("pending_transcript", "")
        live = data.get("live", "")
        stage = data.get("stage", "")
        if pending:
            st.caption("Waiting for the rest of the question")
            st.text(pending)
        if live and live != pending and stage in ("speaking", "aligning", "aligned"):
            st.text(live)
        elif not pending:
            st.caption("Listening for the next question…" if status == "listening" else "Start listening to transcribe speech.")
    st.subheader("Transcript history")
    recent = turns[-20:]
    lookup = {t["turn_id"]: t for t in recent}
    options = ["latest", *reversed(list(lookup))]
    if st.session_state.get("review_turn", "latest") not in options:
        st.session_state["review_turn"] = "latest"

    def label_for(value):
        if value == "latest":
            return "Latest question"
        question = " ".join(lookup[value]["transcript"].split())
        return question[:85] + ("…" if len(question) > 85 else "")

    selected_id = st.selectbox(
        "Review a question", options, format_func=label_for,
        key="review_turn", label_visibility="collapsed",
    )
    selected = recent[-1] if selected_id == "latest" and recent else lookup.get(selected_id)
    if selected:
        with st.container(border=True):
            show_transcript_details(selected)
    else:
        st.caption("Finalized questions will appear here.")

    with st.form("typed_question", clear_on_submit=True, border=False):
        entered = st.text_area(
            "Ask or correct a question", height=90, max_chars=4000,
            placeholder="Type a question…", disabled=status not in ("listening", "reconnecting"),
        )
        if st.form_submit_button("Ask", disabled=status not in ("listening", "reconnecting"), use_container_width=True):
            if not worker.submit_text(entered):
                st.warning("Enter a question while listening.")
            else:
                st.caption("Question submitted. Switch to Answers to read the response.")


initial = worker.snapshot()
active_at_render = initial["status"] in ACTIVE

# All document widgets live on the main script in the sidebar. They are not
# recreated inside the fast fragment and parsing runs only when a file changes.
with st.sidebar:
    st.header("Session setup")
    capture_controls = st.container()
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
    with st.expander("Knowledge base (RAG)", expanded=False):
        knowledge_index, knowledge_ready = knowledge_setup(active_at_render)
    profile = None
    profile_valid = resume_ready and jd_ready
    used_chars = sum(len(x.strip()) for x in (resume, jd, projects, topic))
    try:
        profile = SessionProfile(resume, jd, projects, topic)
    except ValueError as exc:
        profile_valid = False
        st.error(str(exc))
    with st.expander("Speech accuracy", expanded=False):
        vocabulary, vocabulary_ready = vocabulary_setup(profile, knowledge_index, active_at_render)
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
        "Deepgram, along with approved vocabulary hints; transcripts, reviewed contextual term suggestions, reference text and retrieved knowledge excerpts are sent to your configured LLM. "
        "Review uploads and remove confidential or personal details you do not "
        "want to share."
    )

# Keep audio selection and consent together in the sidebar, above the
# reference documents. The prominent Start/Stop control stays in the main
# header in both workspaces. Neither screen changes the running audio worker.
with capture_controls:
    audio_source = st.selectbox(
        "Audio source", ["microphone", "system"], format_func=audio_label,
        key="audio_source", disabled=active_at_render,
        on_change=reset_audio_consent,
    )
    permitted = st.checkbox(
        "I have permission to process this audio, reference text and approved speech hints.",
        key="conversation_consent", disabled=active_at_render,
    )
    allow_groq = False
    if groq_key_configured():
        allow_groq = st.checkbox(
            "Allow Groq fallback for this session",
            key="groq_consent", disabled=active_at_render,
            help="If Cerebras fails, Groq may receive the transcript, recent conversation, resume/JD, approved hints and retrieved passages. Use only permitted data.",
        )
        if allow_groq:
            st.caption("Groq may receive the same approved text and retrieved excerpts as the primary LLM.")
    else:
        st.caption("Optional Groq fallback: set GROQ_API_KEY in .env and restart.")
    if audio_source == "system":
        st.caption(
            "Captures all audio on the default Windows output device, including "
            "notifications. The microphone is not used."
        )
    st.divider()

header, action_col = st.columns([3.4, 1], vertical_alignment="center")
with header:
    st.title("Conversation Assistant")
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
        disabled=not permitted or not profile_valid or not knowledge_ready or not vocabulary_ready,
        use_container_width=True,
        key="start_session",
    ):
        if worker.start(profile, audio_source=audio_source, knowledge_index=knowledge_index, keyterms=vocabulary,
                        **({"allow_groq": True} if allow_groq else {})):
            st.session_state["review_turn"] = "latest"
        st.rerun()

# A view switch never starts a second session or a second audio stream.
workspace_view = st.radio(
    "Workspace", ["Answers", "Transcript"], key="workspace_view",
    horizontal=True, label_visibility="collapsed",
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
        variant = status if status in ACTIVE else "idle"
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
    if active and vocabulary and workspace_view == "Transcript":
        counts = data.get("vocabulary_status", {})
        labels = []
        for model, name in (("flux-general-en", "Flux"), ("nova-3", "Nova-3")):
            if model in counts:
                labels.append(f"{name}: {counts[model]} hints requested")
        if labels:
            st.caption(" · ".join(labels))

    if workspace_view == "Answers":
        answer_workspace(data)
    else:
        transcript_workspace(data)
        health = data.get("health") or {}
        if health:
            seconds = int(health.get("session_seconds", 0))
            hours, remaining = divmod(seconds, 3600)
            minutes, seconds = divmod(remaining, 60)
            st.caption(
                f"Session {hours:d}:{minutes:02d}:{seconds:02d} · "
                f"{health.get('answered_turns', 0)} answered · "
                f"{health.get('failed_turns', 0)} failed · "
                f"{health.get('recovered_connections', 0)} reconnections"
                + (f" · {health.get('groq_answers', 0)}/{health.get('groq_attempts', 0)} Groq answers"
                   if data.get("groq_authorized") or health.get("groq_attempts") else "")
            )
        summary = data.get("summary") or {}
        measured = summary.get("answered_turns_measured", 0)
        if measured:
            stats = summary.get("estimated_speech_end_to_answer", {})
            mean = stats.get("mean_ms")
            avg = f"{mean / 1000:.2f} s average" if mean is not None else "Average unavailable"
            within = summary.get("answers_within_3_seconds", 0)
            st.caption(f"Last session · {measured} measured · {avg} · {within}/{measured} within 3 s")
        if summary.get("held_fragments"):
            st.caption(
                f"Turn assembly · {summary['held_fragments']} held · "
                f"{summary.get('merged_fragments', 0)} joined · "
                f"{summary.get('fragment_timeouts', 0)} timed out"
            )


dashboard()
