import logging
import os
from typing import Optional, Tuple

import gradio as gr

from src.config import DEFAULT_DEPLOYED_CLASSIFIER, DEFAULT_RESPONSE_MODE, LANGUAGE_CHOICES
from src.pipeline.orchestrator import answer_question
from src.speech.transcription import get_transcriber

logger = logging.getLogger(__name__)

PRIVACY_NOTICE = "Local Whisper ASR · Ephemeral temp audio · In-memory only · Synthetic ZIT corpus"

APP_THEME = gr.themes.Base(
    primary_hue="emerald",
    neutral_hue="slate",
    radius_size="md",
)

APP_CSS = """
.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding-top: 1.25rem !important;
}
.cd-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.9rem 1.2rem;
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    background: var(--background-fill-secondary);
    margin-bottom: 0.75rem;
}
.cd-title {
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
}
.cd-badge {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-primary);
    white-space: nowrap;
}
.cd-footer {
    text-align: center;
    font-size: 0.78rem;
    opacity: 0.72;
    margin-top: 0.65rem;
}
"""


def handle_transcribe(audio_filepath: str) -> Tuple[str, str]:
    transcriber = get_transcriber()
    transcript, status_msg, _ = transcriber.transcribe(audio_filepath, delete_after=True)
    return transcript, status_msg


def _format_answer_markdown(resp) -> str:
    lines = [f"**{resp.reply_language}**\n", resp.grounded.answer]
    if resp.grounded.next_steps:
        lines.append("\n**Next Steps**")
        lines.extend(f"- [ ] {step}" for step in resp.grounded.next_steps)
    if resp.grounded.missing_information and resp.grounded.missing_information.lower() != "none":
        lines.append(f"\n> **Not Covered:** {resp.grounded.missing_information}")
    if resp.grounded.cited_passage_ids:
        lines.append(
            f"\n**Sources:** {' '.join(f'`{cid}`' for cid in resp.grounded.cited_passage_ids)}"
        )
    if resp.grounded.citation_warnings:
        lines.append(f"\n*Validator:* {'; '.join(resp.grounded.citation_warnings)}")
    return "\n".join(lines)


def _format_trace_markdown(resp) -> str:
    trace_lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Intent | `{resp.intent.label}` ({resp.intent.confidence:.1%}, {resp.intent.latency_ms:.0f} ms) |",
        f"| Classifier | `{resp.intent.model_used}` |",
        f"| Language Hint | `{resp.query_plan.detected_language_hint}` (multi-part: `{resp.query_plan.is_multipart}`) |",
        f"| Latency | `{resp.total_latency_ms:.0f} ms` total (`{resp.grounded.latency_ms:.0f} ms` generation) |",
        f"| Sub-queries | `{'` · `'.join(resp.query_plan.subqueries)}` |",
        "",
        "**Retrieved Passages**",
    ]
    for rp in resp.top_passages:
        trace_lines.append(
            f"{rp.rank}. `{rp.passage.passage_id}` ({rp.passage.doc_id}, {rp.passage.date}) — "
            f"`{rp.score:.3f}` (dense `{rp.dense_score:.3f}` · bm25 `{rp.lexical_score:.3f}` · intent `+{rp.intent_bonus:.3f}`)"
        )
    if resp.amendment_notes:
        trace_lines.append("\n**Amendments**")
        trace_lines.extend(f"- {note}" for note in resp.amendment_notes)
    return "\n".join(trace_lines)


def _format_passage_cards(resp) -> Tuple[str, str, str]:
    cards = []
    for rp in resp.top_passages:
        p = rp.passage
        badge = "Cited" if p.passage_id in resp.grounded.cited_passage_ids else "Retrieved"
        amend_line = f" · amends `{p.amends_doc_id}`" if p.amends_doc_id else ""
        cards.append(
            f"#### [{p.passage_id}] {p.title} · `{badge}`\n"
            f"`{p.format.upper()}` · `{p.date}` · `v{p.version}` · `{p.section_or_row}`{amend_line}\n\n"
            f"> {p.text}"
        )
    while len(cards) < 3:
        cards.append("")
    return cards[0], cards[1], cards[2]


def handle_ask(
    question_text: str,
    reply_language: str,
    classifier_choice: str,
    response_mode: str = DEFAULT_RESPONSE_MODE,
) -> Tuple[str, str, str, str, str]:
    if not question_text or not question_text.strip():
        return "Enter a question or transcribe a voice note to continue.", "", "", "", ""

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
            "Service temporarily unavailable. Check server logs and retry.",
            "",
            "",
            "",
            "",
        )

    p1, p2, p3 = _format_passage_cards(resp)
    return _format_answer_markdown(resp), _format_trace_markdown(resp), p1, p2, p3


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CampusDesk AI") as demo:
        gr.HTML(
            "<div class='cd-header'>"
            "<div class='cd-title'>CampusDesk AI</div>"
            "<div class='cd-badge'>ZIT Bursary · English &amp; Nigerian Pidgin</div>"
            "</div>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                question_box = gr.Textbox(
                    label="Question",
                    placeholder="Ask about deadlines, eligibility, documents, or fees...",
                    lines=3,
                )
                with gr.Row():
                    reply_lang = gr.Radio(
                        choices=LANGUAGE_CHOICES,
                        value="Nigerian Pidgin",
                        label="Language",
                        scale=3,
                    )
                    submit_btn = gr.Button("Ask", variant="primary", scale=1)

                with gr.Accordion("Voice Input", open=False):
                    audio_in = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        format="wav",
                        label="Audio",
                    )
                    transcribe_btn = gr.Button("Transcribe", variant="secondary")
                    asr_status = gr.Textbox(
                        show_label=False,
                        interactive=False,
                        placeholder="Transcript status",
                    )

                with gr.Accordion("Settings", open=False):
                    clf_choice = gr.Radio(
                        choices=["encoder", "baseline"],
                        value=DEFAULT_DEPLOYED_CLASSIFIER,
                        label="Classifier",
                    )
                    mode_choice = gr.Radio(
                        choices=["verified", "llm"],
                        value=DEFAULT_RESPONSE_MODE,
                        label="Mode",
                    )

                gr.Examples(
                    examples=[
                        ["I fit still apply on 12 June 2026? Which paper I need carry?", "Nigerian Pidgin"],
                        ["I am a full-time 300-level Engineering student with a 2.35 CGPA and no outside scholarship. Am I eligible?", "English"],
                        ["If my ZIT Student ID card don loss before I apply, wetin I go do and how much I go pay for replacement, and which other compulsory papers I need?", "Nigerian Pidgin"],
                        ["What is the final application closing date, and how can a student submit a late appeal if they missed it?", "English"],
                        ["Bursary office dey refund hostel accommodation money for students wey dey stay off-campus during IT?", "Nigerian Pidgin"],
                    ],
                    inputs=[question_box, reply_lang],
                    label="Examples",
                )

            with gr.Column(scale=7):
                with gr.Tabs():
                    with gr.Tab("Answer"):
                        answer_out = gr.Markdown(
                            value="*Ask a question or pick an example to view grounded guidance.*",
                            label="Answer",
                        )
                    with gr.Tab("Sources"):
                        p1_out = gr.Markdown(label="Source 1")
                        p2_out = gr.Markdown(label="Source 2")
                        p3_out = gr.Markdown(label="Source 3")
                    with gr.Tab("Trace"):
                        trace_out = gr.Markdown(label="Trace")

        gr.HTML(f"<div class='cd-footer'>{PRIVACY_NOTICE}</div>")

        transcribe_btn.click(
            fn=handle_transcribe,
            inputs=[audio_in],
            outputs=[question_box, asr_status],
            api_name="handle_transcribe",
        ).then(
            fn=lambda: None,
            inputs=None,
            outputs=[audio_in],
        )
        submit_btn.click(
            fn=handle_ask,
            inputs=[question_box, reply_lang, clf_choice, mode_choice],
            outputs=[answer_out, trace_out, p1_out, p2_out, p3_out],
            api_name="handle_ask",
        )
    return demo


def resolve_server_binding(
    server_name: Optional[str] = None,
    server_port: Optional[int] = None,
) -> Tuple[str, int]:
    is_hosted = bool(os.getenv("SPACE_ID") or os.getenv("PORT"))
    host = server_name or os.getenv("GRADIO_SERVER_NAME") or ("0.0.0.0" if is_hosted else "127.0.0.1")
    port = server_port or int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
    return host, port


def launch_demo(
    share: bool = False,
    server_name: Optional[str] = None,
    server_port: Optional[int] = None,
) -> None:
    host, port = resolve_server_binding(server_name=server_name, server_port=server_port)
    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=8)
    demo.launch(
        share=share,
        server_name=host,
        server_port=port,
        theme=APP_THEME,
        css=APP_CSS,
    )


if __name__ == "__main__":
    launch_demo()
