import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr

from src.config import DEFAULT_DEPLOYED_CLASSIFIER, DEFAULT_RESPONSE_MODE, LANGUAGE_CHOICES
from src.pipeline.orchestrator import answer_question
from src.speech.transcription import get_transcriber

logger = logging.getLogger(__name__)

APP_THEME = gr.themes.Base(
    primary_hue="slate",
    neutral_hue="slate",
    radius_size="lg",
)

APP_CSS = """
.gradio-container {
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 0.65rem 1.25rem 1rem 1.25rem !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
footer {
    display: none !important;
}
#cd-topbar {
    display: flex !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    gap: 0.5rem !important;
    padding: 0.2rem 0 0.55rem 0 !important;
    flex-grow: 0 !important;
}
#cd-brand {
    margin-right: auto !important;
    flex: 0 0 auto !important;
    width: auto !important;
}
.cd-title {
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--body-text-color);
}
#cd-lang {
    flex: 0 0 auto !important;
    width: 160px !important;
    min-width: 150px !important;
    max-width: 170px !important;
    background: transparent !important;
}
#cd-lang .wrap-inner,
#cd-lang input {
    border-radius: 999px !important;
    font-size: 0.84rem !important;
}
#cd-clear {
    flex: 0 0 auto !important;
    width: auto !important;
    border-radius: 999px !important;
    font-size: 0.84rem !important;
    padding: 0.35rem 0.9rem !important;
    box-shadow: none !important;
}
#cd-chat {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#cd-chat .bubble-wrap {
    background: transparent !important;
    padding: 0.25rem 0.15rem !important;
}
#cd-chat .message.bot {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0.25rem 0 !important;
    font-size: 0.96rem !important;
    line-height: 1.65 !important;
}
#cd-chat .message.user {
    border-radius: 18px !important;
    padding: 0.65rem 1rem !important;
    font-size: 0.95rem !important;
    line-height: 1.55 !important;
}
.cd-empty {
    text-align: center;
    padding: 2.5rem 1rem 1.25rem 1rem;
}
.cd-empty h2 {
    margin: 0 0 0.45rem 0;
    font-size: 1.55rem;
    font-weight: 600;
    letter-spacing: -0.025em;
}
.cd-empty p {
    margin: 0 auto;
    max-width: 460px;
    font-size: 0.93rem;
    opacity: 0.72;
    line-height: 1.5;
}
#cd-composer {
    border-radius: 24px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05) !important;
    padding: 0.3rem 0.4rem !important;
    margin-top: 0.35rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
#cd-composer:focus-within {
    box-shadow: 0 6px 26px rgba(0, 0, 0, 0.09) !important;
}
#cd-asr {
    font-size: 0.78rem !important;
    opacity: 0.74;
    padding: 0.25rem 0.85rem 0 0.85rem !important;
}
"""

CHAT_PLACEHOLDER = (
    "<div class='cd-empty'>"
    "<h2>CampusDesk AI</h2>"
    "<p>Ask about ZIT bursary deadlines, eligibility, or required documents by text or voice.</p>"
    "</div>"
)

CHAT_EXAMPLES = [
    {
        "display_text": "Deadline & documents (Pidgin)",
        "text": "I fit still apply on 12 June 2026? Which paper I need carry?",
    },
    {
        "display_text": "300L Engineering CGPA check",
        "text": "I am a full-time 300-level Engineering student with a 2.35 CGPA and no outside scholarship. Am I eligible?",
    },
    {
        "display_text": "Lost ID fee & papers (Pidgin)",
        "text": "If my ZIT Student ID card don loss before I apply, wetin I go do and how much I go pay for replacement, and which other compulsory papers I need?",
    },
    {
        "display_text": "Off-campus hostel refund",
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
        lines.append("\n**Next steps**")
        lines.extend(f"- {step}" for step in resp.grounded.next_steps)
    if resp.grounded.missing_information and resp.grounded.missing_information.lower() != "none":
        lines.append(f"\n> **Not covered:** {resp.grounded.missing_information}")
    if resp.grounded.citation_warnings and not resp.grounded.cited_passage_ids:
        lines.append(f"\n*{'; '.join(resp.grounded.citation_warnings)}*")
    return "\n".join(lines)


def _format_trace_markdown(resp) -> str:
    cited = set(resp.grounded.cited_passage_ids)
    passages = [rp for rp in resp.top_passages if rp.passage.passage_id in cited] or resp.top_passages[:2]
    lines: List[str] = []
    for rp in passages:
        p = rp.passage
        amend_note = f" · updates {p.amends_doc_id}" if p.amends_doc_id else ""
        lines.append(
            f"**{p.passage_id} · {p.title}** ({p.date}{amend_note})\n"
            f"> {p.text}\n"
        )
    if resp.amendment_notes:
        lines.append("**Policy updates**")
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
    classifier_choice: str = DEFAULT_DEPLOYED_CLASSIFIER,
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
    with gr.Blocks(title="CampusDesk AI", fill_height=True) as demo:
        clf_state = gr.State(value=DEFAULT_DEPLOYED_CLASSIFIER)
        mode_state = gr.State(value=DEFAULT_RESPONSE_MODE)

        with gr.Row(elem_id="cd-topbar"):
            gr.HTML("<span class='cd-title'>CampusDesk AI</span>", elem_id="cd-brand")
            reply_lang = gr.Dropdown(
                choices=LANGUAGE_CHOICES,
                value="Nigerian Pidgin",
                show_label=False,
                container=False,
                interactive=True,
                scale=0,
                min_width=155,
                elem_id="cd-lang",
            )
            clear_btn = gr.Button(
                "New chat",
                variant="secondary",
                size="sm",
                scale=0,
                min_width=90,
                elem_id="cd-clear",
            )

        chatbot = gr.Chatbot(
            value=[],
            placeholder=CHAT_PLACEHOLDER,
            examples=CHAT_EXAMPLES,
            container=False,
            scale=1,
            height="68vh",
            min_height=400,
            max_height="74vh",
            layout="bubble",
            group_consecutive_messages=True,
            buttons=["copy"],
            show_label=False,
            elem_id="cd-chat",
        )

        composer = gr.MultimodalTextbox(
            sources=["microphone", "upload"],
            file_types=["audio"],
            file_count="single",
            lines=1,
            max_lines=6,
            placeholder="Ask anything or record a voice note...",
            show_label=False,
            submit_btn=True,
            elem_id="cd-composer",
        )
        asr_notice = gr.Markdown(value="", visible=False, elem_id="cd-asr")

        composer.change(
            fn=handle_composer_audio,
            inputs=[composer],
            outputs=[composer, asr_notice],
            api_name=False,
        )
        composer.submit(
            fn=handle_chat_submit,
            inputs=[composer, chatbot, reply_lang, clf_state, mode_state],
            outputs=[chatbot, composer, asr_notice],
            api_name="handle_chat_submit",
        )
        chatbot.example_select(
            fn=handle_example_select,
            inputs=[chatbot, reply_lang, clf_state, mode_state],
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
        footer_links=[],
        theme=APP_THEME,
        css=APP_CSS,
    )


if __name__ == "__main__":
    launch_demo()
