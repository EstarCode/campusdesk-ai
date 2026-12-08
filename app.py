"""CampusDesk AI — Gradio Bilingual & Voice Campus Bursary Helpdesk."""

import json
import logging
import os
from typing import Optional, Tuple

import gradio as gr

from src.config import DEFAULT_DEPLOYED_CLASSIFIER, DEFAULT_RESPONSE_MODE, LANGUAGE_CHOICES
from src.pipeline.orchestrator import answer_question
from src.speech.transcription import get_transcriber

logger = logging.getLogger(__name__)

PRIVACY_NOTICE = (
    "**Privacy & Safe-Testing Notice:** Voice notes recorded or uploaded in this app are "
    "transcribed using local Whisper ASR into the editable text box and deleted immediately "
    "after transcription (`delete_after=True`). Live queries and transcripts stay strictly in memory "
    "and are never written to disk. All notices, fees, and voice fixtures use fictional ZIT data."
)


def handle_transcribe(audio_filepath: str) -> Tuple[str, str]:
    """Transcribe spoken audio into the editable question box and remove temp audio."""
    transcriber = get_transcriber()
    transcript, status_msg, _ = transcriber.transcribe(audio_filepath, delete_after=True)
    return transcript, status_msg


def _format_answer_markdown(resp) -> str:
    """Format grounded response answer, checklist, missing-info callout, and citations."""
    lines = [f"### Answer ({resp.reply_language})\n", resp.grounded.answer]
    if resp.grounded.next_steps:
        lines.append("\n### Next Steps Checklist")
        lines.extend(f"- [ ] {step}" for step in resp.grounded.next_steps)
    if resp.grounded.missing_information and resp.grounded.missing_information.lower() != "none":
        lines.append(f"\n> **Missing / Unsettled Information:** {resp.grounded.missing_information}")
    if resp.grounded.cited_passage_ids:
        lines.append(
            f"\n**Cited Passages:** {', '.join(f'`{cid}`' for cid in resp.grounded.cited_passage_ids)}"
        )
    if resp.grounded.citation_warnings:
        lines.append(f"\n*Grounding validator note:* {'; '.join(resp.grounded.citation_warnings)}")
    return "\n".join(lines)


def _format_trace_markdown(resp) -> str:
    """Format diagnostic intent, query-plan, retrieval-score, and amendment trace."""
    trace_lines = [
        f"- **Classifier Used:** `{resp.intent.model_used}`",
        f"- **Predicted Intent:** `{resp.intent.label}` (`{resp.intent.confidence:.2%}`, `{resp.intent.latency_ms:.1f} ms`)",
        f"- **Query Plan:** multi-part=`{resp.query_plan.is_multipart}`, detected_hint=`{resp.query_plan.detected_language_hint}`, subqueries=`{resp.query_plan.subqueries}`",
        f"- **Intent Probabilities:** `{json.dumps({k: round(v, 3) for k, v in resp.intent.probabilities.items()})}`",
        f"- **Total Pipeline Latency:** `{resp.total_latency_ms:.0f} ms` (Generator: `{resp.grounded.latency_ms:.0f} ms`)",
        "\n**Top-3 Retrieved Passages (Hybrid Dense + BM25 + Soft Intent Bonus):**",
    ]
    for rp in resp.top_passages:
        trace_lines.append(
            f"{rp.rank}. **`{rp.passage.passage_id}`** ({rp.passage.doc_id}, {rp.passage.date}) — "
            f"total=`{rp.score:.3f}` [dense=`{rp.dense_score:.3f}`, lexical=`{rp.lexical_score:.3f}`, intent_bonus=`{rp.intent_bonus:.3f}`]"
        )
    if resp.amendment_notes:
        trace_lines.append("\n**Amendment Resolution Applied:**")
        trace_lines.extend(f"- {note}" for note in resp.amendment_notes)
    return "\n".join(trace_lines)


def _format_passage_cards(resp) -> Tuple[str, str, str]:
    """Render top-3 retrieved passage cards padded to 3 Gradio Markdown slots."""
    cards = []
    for rp in resp.top_passages:
        p = rp.passage
        badge = "✅ CITED IN ANSWER" if p.passage_id in resp.grounded.cited_passage_ids else "Retrieved (Top-3)"
        amend_line = f"\n**Amends:** `{p.amends_doc_id}` — {p.amends_scope}" if p.amends_doc_id else ""
        cards.append(
            f"#### [{p.passage_id}] {p.title} — *{badge}*\n"
            f"**Format:** `{p.format.upper()}` | **Date:** `{p.date}` | **Version:** `{p.version}` | "
            f"**Location:** `{p.section_or_row}`{amend_line}\n\n"
            f"> {p.text}"
        )
    while len(cards) < 3:
        cards.append("No passage retrieved in this slot.")
    return cards[0], cards[1], cards[2]


def handle_ask(
    question_text: str,
    reply_language: str,
    classifier_choice: str,
    response_mode: str = DEFAULT_RESPONSE_MODE,
) -> Tuple[str, str, str, str, str]:
    """Run CampusDesk RAG pipeline and format grounded reply, trace, and cited source cards."""
    if not question_text or not question_text.strip():
        return "⚠️ Please type your question or transcribe a voice note first.", "", "", "", ""

    try:
        resp = answer_question(
            query=question_text,
            reply_language=reply_language,
            classifier_choice=classifier_choice,
            response_mode=response_mode,
        )
    except Exception:
        logger.exception("Failed to process CampusDesk query")
        return (
            "### CampusDesk is temporarily unavailable\n"
            "Please try again in a moment. If the problem continues, contact the Bursary Office directly.",
            "The request did not complete. Check local model/index setup in the server logs.",
            "",
            "",
            "",
        )

    p1, p2, p3 = _format_passage_cards(resp)
    return _format_answer_markdown(resp), _format_trace_markdown(resp), p1, p2, p3


def build_demo() -> gr.Blocks:
    """Construct the interactive Gradio CampusDesk AI web application."""
    with gr.Blocks(title="CampusDesk AI — ZIT Bursary Helpdesk") as demo:
        gr.Markdown(
            "# CampusDesk AI — Zaria Institute of Technology (ZIT) Bursary Helpdesk\n"
            "Bilingual (**English & Nigerian Pidgin**) helpdesk backed by official ZIT PDF notices and fee CSV schedules."
        )

        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    label="1. Optional Voice Note (English or Nigerian Pidgin)",
                )
                transcribe_btn = gr.Button("Transcribe Voice to Editable Box", variant="secondary")
                asr_status = gr.Textbox(
                    label="Speech Diagnostics / Fallback Notice",
                    interactive=False,
                    value="Type below directly, or record/upload audio and click Transcribe.",
                )
                question_box = gr.Textbox(
                    label="2. Student Question (Review & Edit Transcript Before Submitting)",
                    placeholder="e.g. I fit still apply on 12 June 2026? Which paper I need carry?",
                    lines=3,
                )
                reply_lang = gr.Radio(
                    choices=LANGUAGE_CHOICES,
                    value="Nigerian Pidgin",
                    label="3. Reply Language",
                )
                with gr.Accordion("Advanced diagnostic controls", open=False):
                    clf_choice = gr.Radio(
                        choices=["encoder", "baseline"],
                        value=DEFAULT_DEPLOYED_CLASSIFIER,
                        label="Intent Classifier",
                    )
                    mode_choice = gr.Radio(
                        choices=["verified", "llm"],
                        value=DEFAULT_RESPONSE_MODE,
                        label="Response Mode",
                    )
                submit_btn = gr.Button("Ask CampusDesk AI", variant="primary")

                gr.Examples(
                    examples=[
                        ["I fit still apply on 12 June 2026? Which paper I need carry?", "Nigerian Pidgin"],
                        ["I am a full-time 300-level Engineering student with a 2.35 CGPA and no outside scholarship. Am I eligible?", "English"],
                        ["If my ZIT Student ID card don loss before I apply, wetin I go do and how much I go pay for replacement, and which other compulsory papers I need?", "Nigerian Pidgin"],
                        ["What is the final application closing date, and how can a student submit a late appeal if they missed it?", "English"],
                        ["Bursary office dey refund hostel accommodation money for students wey dey stay off-campus during IT?", "Nigerian Pidgin"],
                    ],
                    inputs=[question_box, reply_lang],
                    label="Sample Acceptance & Edge-Case Queries",
                )

            with gr.Column(scale=7):
                answer_out = gr.Markdown(label="Grounded Guidance & Checklist")
                with gr.Accordion("Technical trace (for support and testing)", open=False):
                    trace_out = gr.Markdown(label="Technical Trace")
                with gr.Accordion("Open exact source passages", open=False):
                    p1_out = gr.Markdown(label="Retrieved Passage 1")
                    gr.Markdown("---")
                    p2_out = gr.Markdown(label="Retrieved Passage 2")
                    gr.Markdown("---")
                    p3_out = gr.Markdown(label="Retrieved Passage 3")

        gr.Markdown(f"---\n{PRIVACY_NOTICE}")

        transcribe_btn.click(
            fn=handle_transcribe,
            inputs=[audio_in],
            outputs=[question_box, asr_status],
        ).then(
            fn=lambda: None,
            inputs=None,
            outputs=[audio_in],
        )
        submit_btn.click(
            fn=handle_ask,
            inputs=[question_box, reply_lang, clf_choice, mode_choice],
            outputs=[answer_out, trace_out, p1_out, p2_out, p3_out],
        )
    return demo


def resolve_server_binding(
    server_name: Optional[str] = None,
    server_port: Optional[int] = None,
) -> Tuple[str, int]:
    """Resolve host and port for local runs, Hugging Face Spaces, and cloud containers."""
    is_hosted = bool(os.getenv("SPACE_ID") or os.getenv("PORT"))
    host = server_name or os.getenv("GRADIO_SERVER_NAME") or ("0.0.0.0" if is_hosted else "127.0.0.1")
    port = server_port or int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    return host, port


def launch_demo(
    share: bool = False,
    server_name: Optional[str] = None,
    server_port: Optional[int] = None,
) -> None:
    """Queue and launch the Gradio CampusDesk AI web application."""
    host, port = resolve_server_binding(server_name=server_name, server_port=server_port)
    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=8)
    demo.launch(share=share, server_name=host, server_port=port)


if __name__ == "__main__":
    launch_demo()
