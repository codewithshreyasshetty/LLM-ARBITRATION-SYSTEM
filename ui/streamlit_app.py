"""Verdict Explorer -- Streamlit UI for the LLM Output Arbitration System.

Run with:  streamlit run ui/streamlit_app.py
Talks directly to the pipeline (no API round-trip needed), and also persists
to the same SQLite audit trail the API uses.
"""
import html
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.analytics import compute_analytics
from app.graph import run_arbitration
from app.storage import init_db, list_verdicts, save_verdict

st.set_page_config(page_title="LLM Arbitration Verdict Explorer", layout="wide")
init_db()

SEVERITY_COLOR = {"low": "#fde68a", "medium": "#fbbf24", "high": "#fb923c", "critical": "#f87171"}


def render_annotated_text(output_text: str, verdict) -> str:
    """Highlight confirmed issues (red), low-confidence flags (yellow), in the
    original text using simple substring markup."""
    escaped = html.escape(output_text)
    confirmed_quotes = {ci.quote for ci in verdict.confirmed_issues}
    dismissed_quotes = {df.quote for df in verdict.dismissed_flags}

    replacements = []
    for q in confirmed_quotes:
        if q and q in output_text:
            replacements.append((q, "confirmed"))
    for q in dismissed_quotes:
        if q and q in output_text and q not in confirmed_quotes:
            replacements.append((q, "dismissed"))

    for quote, kind in sorted(replacements, key=lambda x: -len(x[0])):
        color = "#fecaca" if kind == "confirmed" else "#bbf7d0"
        label = "confirmed issue" if kind == "confirmed" else "dismissed flag"
        safe_quote = html.escape(quote)
        marker = f'<mark style="background:{color}" title="{label}">{safe_quote}</mark>'
        escaped = escaped.replace(safe_quote, marker)

    return f'<div style="white-space:pre-wrap;line-height:1.6">{escaped}</div>'


def run_single(output_text: str, original_prompt: str | None):
    with st.spinner("Dispatching critics and adjudicating..."):
        verdict = run_arbitration(output_text, original_prompt)
        save_verdict(verdict, output_text, original_prompt)
    return verdict


def show_verdict(output_text: str, verdict):
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Annotated Output")
        st.markdown(render_annotated_text(output_text, verdict), unsafe_allow_html=True)
        st.caption(":red_circle: confirmed issue &nbsp;&nbsp; :green_circle: dismissed flag")

    with col2:
        st.metric("Overall Score", f"{verdict.overall_score}/10")
        st.metric("Confidence", f"{verdict.confidence*100:.0f}%")
        if verdict.degraded_dimensions:
            st.warning(f"Degraded dimensions: {', '.join(d.value for d in verdict.degraded_dimensions)}")
        st.write("**Summary**")
        st.write(verdict.summary)

    st.subheader("Critic Comparison")
    rows = []
    for r in verdict.critic_reports:
        rows.append(
            {
                "Dimension": r.dimension.value,
                "Model": r.critic_model,
                "Score": f"{r.score}/5",
                "Confidence": f"{r.confidence:.2f}",
                "# Issues": len(r.issues),
                "Reasoning": r.reasoning,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if verdict.disagreements:
        st.subheader("Detected Disagreements")
        for d in verdict.disagreements:
            st.markdown(f"- :orange[**{d.kind}**] ({', '.join(x.value for x in d.dimensions)}): {d.description}")
    else:
        st.info("No disagreements detected between critics.")

    if verdict.confirmed_issues:
        st.subheader("Confirmed Issues")
        for ci in verdict.confirmed_issues:
            st.markdown(f"- **[{ci.severity.value}]** `{ci.quote}` — {ci.problem}  \n  _{ci.evidence}_")

    if verdict.dismissed_flags:
        with st.expander("Dismissed Flags"):
            for df in verdict.dismissed_flags:
                st.markdown(f"- `{df.quote}` (from {df.original_critic.value} critic) — {df.reasoning}")


st.title("🧑‍⚖️ LLM Output Arbitration — Verdict Explorer")

tab_single, tab_batch, tab_history, tab_analytics = st.tabs(
    ["Single Arbitration", "Batch Mode", "History", "Analytics"]
)

with tab_single:
    original_prompt = st.text_area("Original prompt (optional)", height=80)
    output_text = st.text_area("LLM output to evaluate", height=200)
    if st.button("Arbitrate", type="primary", disabled=not output_text.strip()):
        verdict = run_single(output_text, original_prompt or None)
        st.session_state["last_verdict"] = (output_text, verdict)

    if "last_verdict" in st.session_state:
        text, verdict = st.session_state["last_verdict"]
        show_verdict(text, verdict)

with tab_batch:
    st.write("Paste multiple outputs, separated by a line containing only `---`.")
    batch_text = st.text_area("Batch input", height=250, placeholder="Output 1...\n---\nOutput 2...\n---\nOutput 3...")
    if st.button("Run Batch", disabled=not batch_text.strip()):
        chunks = [c.strip() for c in batch_text.split("\n---\n") if c.strip()]
        results = []
        progress = st.progress(0.0)
        for i, chunk in enumerate(chunks):
            v = run_single(chunk, None)
            results.append(
                {
                    "excerpt": (chunk[:80] + "...") if len(chunk) > 80 else chunk,
                    "overall_score": v.overall_score,
                    "issues_found": len(v.confirmed_issues),
                    "confidence": v.confidence,
                }
            )
            progress.progress((i + 1) / len(chunks))
        st.dataframe(
            pd.DataFrame(results).sort_values("overall_score"),
            use_container_width=True,
            hide_index=True,
        )

with tab_history:
    rows = list_verdicts(limit=200)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No arbitrations recorded yet.")

with tab_analytics:
    stats = compute_analytics()
    st.json(stats)
