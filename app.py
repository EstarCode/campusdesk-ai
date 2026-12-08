import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr

from src.config import DEFAULT_DEPLOYED_CLASSIFIER, DEFAULT_RESPONSE_MODE, LANGUAGE_CHOICES
from src.pipeline.orchestrator import answer_question
from src.speech.transcription import get_transcriber

logger = logging.getLogger(__name__)

PRIVACY_NOTICE = "Local Whisper ASR · Ephemeral temp audio · In-memory only · Synthetic ZIT corpus"

APP_THEME = gr.themes.Base(
    primary_hue="emerald",
    neutral_hue="slate",
    radius_size="lg",
)

APP_CSS = """
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 0.9rem 1rem !important;
}
.cd-topbar {
    align-items: center !important;
    justify-content: space-between !important;
    padding: 0.45rem 0.2rem 0.6rem 0.2rem !important;
    border-bottom: 1px solid var(--border-color-primary);
    margin-bottom: 0.5rem !important;
}
.cd-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.cd-brand-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.cd-brand-tag {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    opacity: 0.85;
}
.cd-lang-pill .wrap {
    gap: 0.35rem !important;
}
.cd-asr-status {
    font-size: 0.8rem !important;
    opacity: 0.82;
    padding: 0.15rem 0.35rem !important;
}
.cd-footer {
    text-align: center;
    font-size: 0.75rem;
    opacity: 0.65;
    margin-top: 0.45rem;
}
"""

CHAT_PLACEHOLDER = (
    "<div style='text-align:center; padding: 1.5rem 1rem;'>"
    "<h2 style='margin:0 0 0.35rem 0; font-weight:700;'>CampusDesk AI</h2>"
    "<p style='margin:0; opacity:0.75;'>ZIT Bursary Assistant · Ask by text or microphone in English or Nigerian Pidgin</p>"
    "</div>"
)

CHAT_EXAMPLES = [
    {
        "display_text": "Deadline & required papers (Pidgin)",
        "text": "I fit still apply on 12 June 2026? Which paper I need carry?",
    },
    {
        "display_text": "300-level Engineering CGPA eligibility",
        "text": "I am a full-time 300-level Engineering student with a 2.35 CGPA and no outside scholarship. Am I eligible?",
    },
    {
        "display_text": "Lost ID fee & documents (Pidgin)",
        "text": "If my ZIT Student ID card don loss before I apply, wetin I go do and how much I go pay for replacement, and which other compulsory papers I need?",
    },
    {
        "display_text": "Off-campus hostel refund check",
        "text": "Does the bursary office refund hostel accommodation fees for students living off-campus during industrial training?",
    },
]


def handle_transcribe(audio_filepath: str) -> Tuple[str, str]:
    transcriber = get_transcriber()
    transcript, status_msg, _ = transcriber.transcribe(audio_filepath, delete_after=True)
    return transcript, status_msg


def _format_answer_markdown(resp) -> str:
    lines = [resp.grounded.answer]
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
    lines = [
        f"**Intent:** `{resp.intent.label}` ({resp.intent.confidence:.1%}) · "
        f"**Classifier:** `{resp.intent.model_used}` · "
        f"**Sub-queries:** `{'` · `'.join(resp.query_plan.subqueries)}`",
        "",
    ]
    for rp in resp.top_passages:
        p = rp.passage
        badge = "Cited" if p.passage_id in resp.grounded.cited_passage_ids else "Retrieved"
        amend_note = f" · amends `{p.amends_doc_id}`" if p.amends_doc_id else ""
        lines.append(
            f"**{rp.rank}. [{p.passage_id}] {p.title}** · `{badge}` · score `{rp.score:.3f}`"
            f" (`{p.format.upper()}`, `{p.date}`, `v{p.version}`, `{p.section_or_row}`{amend_note})\n"
            f"> {p.text}\n"
        )
    if resp.amendment_notes:
        lines.append("**Amendments Applied**")
        lines.extend(f"- {note}" for note in resp.amendment_notes)
    return "\n".join(lines)


def _extract_audio_path(file_item: Any) -> Optional[str]:
    if isinstance(file_item, dict):
        return file_item.get("path")
    if isinstance(file_item, str):
        return file_item
    return getattr(file_item, "path", None)


def handle_composer_audio(payload: Optional[Dict[str, Any]]):
    if not payload or not payload.get("files"):
        return gr.skip(), gr.skip()
    audio_path = _extract_audio_path(payload["files"][0])
    if not audio_path:
        return gr.skip(), gr.skip()
    transcript, status_msg = handle_transcribe(audio_path)
    existing_text = (payload.get("text") or "").strip()
    merged = f"{existing_text} {transcript}".strip() if existing_text and transcript else (transcript or existing_text)
    return (
        gr.update(value={"text": merged, "files": []}),
        gr.update(value=f"*{status_msg}*", visible=bool(status_msg)),
    )


def _append_turn(
    history: Optional[List[Dict[str, Any]]],
    query: str,
    reply_language: str,
    classifier_choice: str,
    response_mode: str,
) -> List[Dict[str, Any]]:
    messages = list(history or [])
    messages.append({"role": "user", "content": query})
    try:
        resp = answer_question(
            query=query,
            reply_language=reply_language,
            classifier_choice=classifier_choice,
            response_mode=response_mode,
        )
        cited_label = ", ".join(resp.grounded.cited_passage_ids) if resp.grounded.cited_passage_ids else "No direct match"
        messages.append(
            {
                "role": "assistant",
                "content": _format_trace_markdown(resp),
                "metadata": {
                    "title": f"Sources · {cited_label}",
                    "log": f"{resp.intent.label} · {resp.intent.confidence:.0%}",
                    "duration": round(resp.total_latency_ms / 1000.0, 2),
                    "status": "done",
                },
            }
        )
        messages.append({"role": "assistant", "content": _format_answer_markdown(resp)})
    except Exception:
        logger.exception("Failed to process CampusDesk chat turn")
        messages.append(
            {
                "role": "assistant",
                "content": "Service temporarily unavailable. Check server logs and retry.",
            }
        )
    return messages


def handle_chat_submit(
    payload: Optional[Union[Dict[str, Any], str]],
    history: Optional[List[Dict[str, Any]]],
    reply_language: str,
    classifier_choice: str,
    response_mode: str = DEFAULT_RESPONSE_MODE,
):
    if isinstance(payload, dict):
        text_part = (payload.get("text") or "").strip()
        files = payload.get("files") or []
        if files:
            audio_path = _extract_audio_path(files[0])
            if audio_path:
                transcript, status_msg = handle_transcribe(audio_path)
                if not transcript:
                    return (
                        list(history or []),
                        {"text": text_part, "files": []},
                        gr.update(value=f"*{status_msg}*", visible=True),
                    )
                text_part = f"{text_part} {transcript}".strip() if text_part else transcript
    else:
        text_part = (payload or "").strip()

    if not text_part:
        return (
            list(history or []),
            {"text": "", "files": []},
            gr.update(value="*Enter a question or record a voice note first.*", visible=True),
        )

    updated = _append_turn(history, text_part, reply_language, classifier_choice, response_mode)
    return updated, {"text": "", "files": []}, gr.update(value="", visible=False)


def handle_example_select(
    history: Optional[List[Dict[str, Any]]],
    reply_language: str,
    classifier_choice: str,
    response_mode: str,
    evt: gr.SelectData,
):
    query = evt.value.get("text", "") if isinstance(evt.value, dict) else str(evt.value or "")
    if not query.strip():
        return list(history or []), gr.update(value="", visible=False)
    updated = _append_turn(history, query.strip(), reply_language, classifier_choice, response_mode)
    return updated, gr.update(value="", visible=False)


def handle_clear():
    return [], {"text": "", "files": []}, gr.update(value="", visible=False)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CampusDesk AI") as demo:
        with gr.Sidebar(open=False, width=280):
            gr.Markdown("### Settings")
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
            gr.Markdown(
                "---\n**CampusDesk AI**\n\n"
                "9 ZIT bursary notices (PDF + CSV) · Bilingual English & Nigerian Pidgin."
            )

        with gr.Row(elem_classes=["cd-topbar"]):
            gr.HTML(
                "<div class='cd-brand'>"
                "<span class='cd-brand-title'>CampusDesk AI</span>"
                "<span class='cd-brand-tag'>ZIT Bursary</span>"
                "</div>"
            )
            with gr.Row(elem_classes=["cd-lang-pill"]):
                reply_lang = gr.Radio(
                    choices=LANGUAGE_CHOICES,
                    value="Nigerian Pidgin",
                    show_label=False,
                    scale=3,
                )
                clear_btn = gr.Button("New chat", variant="secondary", size="sm", scale=1)

        chatbot = gr.Chatbot(
            value=[],
            placeholder=CHAT_PLACEHOLDER,
            examples=CHAT_EXAMPLES,
            height="63vh",
            min_height=420,
            layout="bubble",
            group_consecutive_messages=True,
            buttons=["copy"],
            show_label=False,
        )

        composer = gr.MultimodalTextbox(
            sources=["microphone", "upload"],
            file_types=["audio"],
            file_count="single",
            lines=1,
            max_lines=6,
            placeholder="Message CampusDesk AI or record a voice note...",
            show_label=False,
            submit_btn=True,
        )
        asr_notice = gr.Markdown(value="", visible=False, elem_classes=["cd-asr-status"])

        gr.HTML(f"<div class='cd-footer'>{PRIVACY_NOTICE}</div>")

        composer.change(
            fn=handle_composer_audio,
            inputs=[composer],
            outputs=[composer, asr_notice],
            api_name=False,
        )
        composer.submit(
            fn=handle_chat_submit,
            inputs=[composer, chatbot, reply_lang, clf_choice, mode_choice],
            outputs=[chatbot, composer, asr_notice],
            api_name="handle_chat_submit",
        )
        chatbot.example_select(
            fn=handle_example_select,
            inputs=[chatbot, reply_lang, clf_choice, mode_choice],
            outputs=[chatbot, asr_notice],
            api_name=False,
        )
        clear_btn.click(
            fn=handle_clear,
            inputs=None,
            outputs=[chatbot, composer, asr_notice],
            api_name=False,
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
