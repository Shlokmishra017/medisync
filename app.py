"""MediSync AI — Medical Document Parsing & Human-in-the-Loop Verification System."""

from __future__ import annotations

import streamlit as st

from modules.document_parser import (
    DocumentParseError,
    ParsedDocument,
    parse_raw_text,
    parse_uploaded_file,
)
from modules.export_engine import (
    export_actions_to_csv,
    export_actions_to_json,
    filter_actions_for_export,
)
from modules.groq_engine import GroqExtractionError, extract_health_actions
from modules.schemas import (
    ActionCategory,
    ApprovalStatus,
    HealthAction,
    PriorityLevel,
)
from modules.utils import (
    actions_to_dataframe,
    compute_action_counts,
    dataframe_to_actions,
    deduplicate_actions,
    get_groq_model,
    is_api_key_configured,
)

# ---------------------------------------------------------------------------
# Page config & Healthcare SaaS Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MediSync AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --navy: #0F2942;
        --teal: #0F766E;
        --emerald: #059669;
        --bg: #F8FAFC;
        --card-bg: #FFFFFF;
        --border: #E2E8F0;
        --muted: #64748B;
    }

    .stApp {
        background-color: var(--bg);
        color: var(--navy);
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--border);
    }

    .brand-box {
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--navy);
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.78rem;
        color: var(--muted);
        margin: 0.2rem 0 0 0;
    }

    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        border: 1px solid #CCFBF1;
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
    }
    .hero-card h1 {
        color: var(--navy);
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }
    .hero-card p {
        color: var(--muted);
        font-size: 0.95rem;
        margin: 0;
    }

    .metric-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 41, 66, 0.04);
    }
    .metric-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--muted);
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--navy);
        line-height: 1.1;
    }
    .metric-accent-pending { color: #B45309; }
    .metric-accent-approved { color: #047857; }
    .metric-accent-rejected { color: #B91C1C; }
    .metric-accent-review { color: #0F766E; }

    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-ok {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .pill-warn {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }

    .disclaimer-bar {
        background: #F1F5F9;
        border: 1px solid var(--border);
        border-left: 4px solid var(--teal);
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        font-size: 0.82rem;
        color: #334155;
        margin-top: 1rem;
    }

    div.stButton > button[kind="primary"] {
        background-color: var(--teal);
        border-color: var(--teal);
        color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0D9488;
        border-color: #0D9488;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "parsed_doc": None,
        "actions": [],
        "document_notes": "",
        "extraction_warnings": [],
        "model_used": "",
        "export_confirmed": False,
        "active_page": "Dashboard",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ---------------------------------------------------------------------------
# Reusable UI Helpers
# ---------------------------------------------------------------------------
def _render_metric_cards(counts: dict[str, int]) -> None:
    cols = st.columns(5)
    cards = [
        ("Total Actions", counts["total"], ""),
        ("Pending Review", counts["pending"], "metric-accent-pending"),
        ("Approved", counts["approved"], "metric-accent-approved"),
        ("Rejected", counts["rejected"], "metric-accent-rejected"),
        ("Flagged for Review", counts["needs_review"], "metric-accent-review"),
    ]
    for col, (label, value, accent) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value {accent}">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_disclaimer() -> None:
    st.markdown(
        """
        <div class="disclaimer-bar">
            <strong>Privacy &amp; Clinical Notice:</strong> MediSync AI is a document-processing
            and organizational tool—not a medical diagnosis or treatment system. Uploaded documents
            are processed in memory and are not persisted to a database. Always verify extracted
            health actions against the original clinical document or with a qualified clinician.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_upload_section() -> None:
    st.subheader("Document Ingestion")
    input_mode = st.radio(
        "Choose input source",
        ["Upload PDF / TXT File", "Paste Medical Text"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_mode == "Upload PDF / TXT File":
        uploaded = st.file_uploader(
            "Upload a medical report (.pdf or .txt)",
            type=["pdf", "txt"],
            help="Files are processed strictly in memory. Maximum size: 15 MB.",
        )
        if uploaded is not None:
            if st.button("Extract Text from File", type="primary"):
                try:
                    doc = parse_uploaded_file(uploaded.getvalue(), uploaded.name)
                    st.session_state["parsed_doc"] = doc
                    st.session_state["export_confirmed"] = False
                    st.success(
                        f"Parsed **{doc.filename}** ({doc.page_count} page(s), "
                        f"{doc.word_count} words)."
                    )
                except DocumentParseError as exc:
                    st.error(str(exc))
    else:
        pasted = st.text_area(
            "Paste medical report or discharge summary text",
            height=200,
            placeholder=(
                "Example: Continue Lisinopril 10 mg PO once daily. "
                "Schedule follow-up with Dr. Patel in 4 weeks..."
            ),
        )
        if st.button("Load Pasted Text", type="primary"):
            try:
                doc = parse_raw_text(pasted)
                st.session_state["parsed_doc"] = doc
                st.session_state["export_confirmed"] = False
                st.success(
                    f"Loaded pasted text ({doc.word_count} words, {doc.char_count} characters)."
                )
            except DocumentParseError as exc:
                st.error(str(exc))

    doc: ParsedDocument | None = st.session_state.get("parsed_doc")
    if doc is not None:
        st.info(
            f"Active document: **{doc.filename}** | Type: `{doc.file_type}` | "
            f"Pages: **{doc.page_count}** | Words: **{doc.word_count}**"
        )
        with st.expander("Preview Extracted Raw Text", expanded=False):
            st.text_area(
                "Extracted text (read-only reference)",
                value=doc.text,
                height=260,
                disabled=True,
                label_visibility="collapsed",
            )

        st.markdown("#### Run AI Health-Action Extraction")
        configured = is_api_key_configured()
        if not configured:
            st.warning(
                "GROQ_API_KEY is not configured. Create a `.env` file from `.env.example` "
                "with your Groq API key to run live LLM extraction."
            )

        col_btn, col_model = st.columns([2, 3])
        with col_btn:
            run_extract = st.button(
                "Extract Health Actions with Groq AI",
                type="primary",
                disabled=not configured,
                use_container_width=True,
            )
        with col_model:
            st.caption(f"Configured model: `{get_groq_model()}` · JSON schema validated via Pydantic")

        if run_extract:
            with st.spinner("Analyzing document with Groq LLM..."):
                try:
                    result = extract_health_actions(doc.text)
                    st.session_state["actions"] = result.actions
                    st.session_state["document_notes"] = result.document_notes or ""
                    st.session_state["extraction_warnings"] = result.warnings
                    st.session_state["model_used"] = result.model_used
                    st.session_state["export_confirmed"] = False
                    if result.actions:
                        st.success(
                            f"Extracted **{len(result.actions)}** structured health action(s). "
                            "Proceed to **Review Actions** to verify each item."
                        )
                    else:
                        st.info("No explicit actionable health instructions were found.")
                except GroqExtractionError as exc:
                    st.error(str(exc))


def _render_review_section() -> None:
    st.subheader("Human-in-the-Loop Verification Table")
    actions: list[HealthAction] = st.session_state.get("actions", [])

    if st.session_state.get("document_notes"):
        st.info(f"**Document Context / Non-Actionable Notes:** {st.session_state['document_notes']}")

    for warn in st.session_state.get("extraction_warnings", []):
        st.warning(warn)

    # Filter & quick bulk controls
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2, 1.2, 1.2, 1.2])
    with ctrl_col1:
        status_filter = st.selectbox(
            "Filter by status",
            ["All", "Pending", "Approved", "Rejected"],
            index=0,
        )
    with ctrl_col2:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        if st.button("Approve All Pending", use_container_width=True, disabled=not actions):
            for item in actions:
                if str(item.status) == ApprovalStatus.PENDING.value:
                    item.status = ApprovalStatus.APPROVED.value
            st.session_state["export_confirmed"] = False
            st.rerun()
    with ctrl_col3:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        if st.button("Reject Flagged", use_container_width=True, disabled=not actions):
            for item in actions:
                if item.needs_review and str(item.status) == ApprovalStatus.PENDING.value:
                    item.status = ApprovalStatus.REJECTED.value
            st.session_state["export_confirmed"] = False
            st.rerun()
    with ctrl_col4:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        if st.button("Clear All Actions", use_container_width=True, disabled=not actions):
            st.session_state["actions"] = []
            st.session_state["export_confirmed"] = False
            st.rerun()

    # Filtered view for editing
    if status_filter == "All":
        visible_actions = actions
    else:
        visible_actions = [a for a in actions if str(a.status) == status_filter]

    df = actions_to_dataframe(visible_actions)

    st.caption(
        "Edit any field directly in the table, add a new row at the bottom, or select rows "
        "and press Delete to remove them. Click **Save Changes** to apply edits."
    )

    edited_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key=f"actions_editor_{status_filter}",
        column_config={
            "id": st.column_config.TextColumn("ID", disabled=True, width="small"),
            "category": st.column_config.SelectboxColumn(
                "Category",
                options=[c.value for c in ActionCategory],
                required=True,
                width="small",
            ),
            "action": st.column_config.TextColumn(
                "Action Description",
                required=True,
                width="large",
            ),
            "details": st.column_config.TextColumn("Details / Dosage", width="medium"),
            "date": st.column_config.TextColumn("Date / Timeframe", width="small"),
            "priority": st.column_config.SelectboxColumn(
                "Priority",
                options=[p.value for p in PriorityLevel],
                required=True,
                width="small",
            ),
            "source_text": st.column_config.TextColumn(
                "Source Quote",
                width="large",
            ),
            "status": st.column_config.SelectboxColumn(
                "Status",
                options=[s.value for s in ApprovalStatus],
                required=True,
                width="small",
            ),
            "needs_review": st.column_config.CheckboxColumn("Flagged", width="small"),
            "review_note": st.column_config.TextColumn("Review Note", width="medium"),
        },
    )

    if st.button("Save Changes", type="primary"):
        updated_visible, errors = dataframe_to_actions(edited_df)
        if errors:
            for err in errors:
                st.error(err)
        else:
            if status_filter == "All":
                merged = updated_visible
            else:
                kept = [a for a in actions if str(a.status) != status_filter]
                merged = kept + updated_visible
            deduped, removed = deduplicate_actions(merged)
            st.session_state["actions"] = deduped
            st.session_state["export_confirmed"] = False
            msg = f"Saved {len(deduped)} action(s)."
            if removed:
                msg += f" Removed {removed} duplicate(s)."
            st.success(msg)
            st.rerun()

    # Manual Entry Form
    with st.expander("Add Manual Health Action", expanded=False):
        with st.form("manual_action_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                m_category = st.selectbox(
                    "Category",
                    options=[c.value for c in ActionCategory],
                )
            with c2:
                m_priority = st.selectbox(
                    "Priority",
                    options=[p.value for p in PriorityLevel],
                    index=1,
                )
            with c3:
                m_status = st.selectbox(
                    "Initial Status",
                    options=[s.value for s in ApprovalStatus],
                    index=0,
                )
            m_action = st.text_input("Action Description *")
            m_details = st.text_input("Details (dosage, frequency, instructions)")
            m_date = st.text_input("Date / Timeframe")
            m_source = st.text_input("Source Reference (optional)")

            submitted = st.form_submit_button("Add Action")
            if submitted:
                if not m_action.strip():
                    st.error("Action description is required.")
                else:
                    new_item = HealthAction(
                        category=m_category,
                        action=m_action.strip(),
                        details=m_details.strip(),
                        date=m_date.strip(),
                        priority=m_priority,
                        source_text=m_source.strip(),
                        status=m_status,
                    )
                    st.session_state["actions"].append(new_item)
                    st.session_state["export_confirmed"] = False
                    st.success("Added manual health action.")
                    st.rerun()


def _render_export_section() -> None:
    st.subheader("Export Verified Health Actions")
    actions: list[HealthAction] = st.session_state.get("actions", [])
    counts = compute_action_counts(actions)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Approved", counts["approved"])
    col_b.metric("Pending Review", counts["pending"])
    col_c.metric("Rejected", counts["rejected"])

    if not actions:
        st.info("No health actions available to export yet. Upload and extract a document first.")
        return

    with st.expander("Export Scope Options", expanded=False):
        include_pending = st.checkbox("Include Pending actions", value=False)
        include_rejected = st.checkbox("Include Rejected actions", value=False)

    selected = filter_actions_for_export(
        actions,
        include_pending=include_pending,
        include_rejected=include_rejected,
    )
    st.write(f"Records selected for export: **{len(selected)}**")

    if not selected:
        st.warning(
            "No actions match the selected export scope. Approve actions in the Review tab "
            "or adjust the export options above."
        )
        return

    confirmed = st.checkbox(
        "I confirm that I have reviewed the selected health actions and verified their accuracy.",
        value=st.session_state.get("export_confirmed", False),
        key="confirm_export_checkbox",
    )
    st.session_state["export_confirmed"] = confirmed

    doc: ParsedDocument | None = st.session_state.get("parsed_doc")
    source_name = doc.filename if doc else ""

    json_data = export_actions_to_json(
        actions,
        include_pending=include_pending,
        include_rejected=include_rejected,
        source_filename=source_name,
    )
    csv_data = export_actions_to_csv(
        actions,
        include_pending=include_pending,
        include_rejected=include_rejected,
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download JSON",
            data=json_data,
            file_name="medisync_verified_actions.json",
            mime="application/json",
            disabled=not confirmed,
            type="primary",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="medisync_verified_actions.csv",
            mime="text/csv",
            disabled=not confirmed,
            use_container_width=True,
        )

    if confirmed:
        with st.expander("Preview JSON Output", expanded=False):
            st.code(json_data, language="json")


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <p class="brand-title">MediSync AI</p>
            <p class="brand-sub">Medical Document Parsing &amp; HITL Verification</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_options = [
        "Dashboard",
        "Upload Documents",
        "Review Actions",
        "Export Data",
    ]
    selected_page = st.radio(
        "Navigation",
        nav_options,
        index=nav_options.index(st.session_state["active_page"]),
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = selected_page

    st.markdown("---")
    st.markdown("**API Connection Status**")
    if is_api_key_configured():
        st.markdown(
            '<span class="status-pill pill-ok">● Groq API Key Configured</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model: `{get_groq_model()}`")
    else:
        st.markdown(
            '<span class="status-pill pill-warn">● API Key Missing</span>',
            unsafe_allow_html=True,
        )
        st.caption("Set `GROQ_API_KEY` in `.env` to enable live extraction.")

    st.markdown("---")
    counts_sidebar = compute_action_counts(st.session_state.get("actions", []))
    st.caption(
        f"Session actions: **{counts_sidebar['total']}** total · "
        f"**{counts_sidebar['approved']}** approved"
    )


# ---------------------------------------------------------------------------
# Main Content Router
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>MediSync AI Workspace</h1>
        <p>Transform unstructured medical documents into structured, human-verified health actions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

counts = compute_action_counts(st.session_state.get("actions", []))
_render_metric_cards(counts)
st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)

if selected_page == "Dashboard":
    _render_upload_section()
    st.markdown("---")
    _render_review_section()
    st.markdown("---")
    _render_export_section()
elif selected_page == "Upload Documents":
    _render_upload_section()
elif selected_page == "Review Actions":
    _render_review_section()
elif selected_page == "Export Data":
    _render_export_section()

_render_disclaimer()
