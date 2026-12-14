try:
    import spaces
except ImportError:
    class _LocalSpaces:
        @staticmethod
        def GPU(func=None, **_kwargs):
            if func is not None:
                return func
            return lambda f: f

    spaces = _LocalSpaces()

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gradio as gr

from src.config import (
    DEFAULT_DEPLOYED_CLASSIFIER,
    DEFAULT_RESPONSE_MODE,
    LANGUAGE_CHOICES,
    TRANSLATION_LANGUAGE_CHOICES,
    get_hf_token,
)
from src.pipeline.orchestrator import answer_question
from src.pipeline.query_planner import detect_language_hint
from src.speech.transcription import get_transcriber

logger = logging.getLogger(__name__)

APP_TITLE = "CampusMind AI"
LANGUAGE_MODE_CHOICES = ["Auto", *LANGUAGE_CHOICES]
_INLINE_CITATION_RE = re.compile(r"\s*\[N\d{2}-[PR]\d{2}(?:,\s*N\d{2}-[PR]\d{2})*\]")

APP_THEME = gr.themes.Base(
    primary_hue="slate",
    neutral_hue="slate",
    radius_size="lg",
)

APP_CSS = """
.gradio-container {
    max-width: 800px !important;
    margin: 0 auto !important;
    padding: 0.65rem 1.25rem 0.75rem 1.25rem !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
footer {
    display: none !important;
}
#cd-topbar {
    display: flex !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    gap: 0.55rem !important;
    padding: 0.25rem 0 0.65rem 0 !important;
    margin-bottom: 0.3rem !important;
    border-bottom: 1px solid var(--border-color-primary) !important;
    flex-grow: 0 !important;
}
#cd-brand {
    margin-right: auto !important;
    flex: 0 0 auto !important;
    width: auto !important;
}
.cd-brand-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.cd-title {
    font-size: 1.04rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--body-text-color);
}
.cd-badge {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.14rem 0.52rem;
    border-radius: 999px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    color: var(--body-text-color-subdued);
}
#cd-topbar > .form {
    flex: 0 0 auto !important;
    width: auto !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#cd-lang {
    flex: 0 0 auto !important;
    width: 150px !important;
    min-width: 132px !important;
    max-width: 168px !important;
    background: transparent !important;
}
#cd-lang .wrap {
    border-radius: 999px !important;
    min-height: 34px !important;
    font-size: 0.84rem !important;
}
#cd-clear {
    flex: 0 0 auto !important;
    width: auto !important;
    height: 34px !important;
    border-radius: 999px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 0 0.95rem !important;
    box-shadow: none !important;
}
#cd-chat {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#cd-chat .placeholder {
    border: none !important;
    background: transparent !important;
}
#cd-chat .bubble-wrap {
    background: transparent !important;
    padding: 0.35rem 0 !important;
}
#cd-chat .thought-group {
    border-radius: 14px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    padding: 0.55rem 0.9rem !important;
    margin: 0.25rem 0 0.5rem 0 !important;
}
#cd-chat .bubble.bot-row {
    max-width: 100% !important;
}
#cd-chat .user-row.bubble {
    max-width: 78% !important;
}
#cd-chat .bot,
#cd-chat .bot .message-bubble-border {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    font-size: 0.96rem !important;
    line-height: 1.65 !important;
}
#cd-chat .user {
    border-radius: 20px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    color: var(--body-text-color) !important;
    padding: 0.68rem 1.05rem !important;
    font-size: 0.95rem !important;
    line-height: 1.55 !important;
    overflow-wrap: anywhere !important;
}
#cd-chat .examples {
    padding: 0.85rem 0 0 0 !important;
    margin: 0 auto !important;
    gap: 0.65rem !important;
    max-width: 660px !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    grid-auto-rows: 1fr !important;
}
#cd-chat .example {
    height: 100% !important;
    padding: 0.8rem 1rem !important;
    border-radius: 14px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--background-fill-secondary) !important;
    flex-direction: row !important;
    align-items: center !important;
    text-align: left !important;
    box-shadow: none !important;
    transition: border-color 0.15s ease, transform 0.15s ease, background 0.15s ease !important;
}
#cd-chat .example:hover {
    border-color: var(--neutral-400) !important;
    transform: translateY(-1px) !important;
}
#cd-chat .example-icons-grid {
    display: none !important;
}
#cd-chat .example-text-content {
    margin-top: 0 !important;
}
#cd-chat .example-text {
    font-size: 0.88rem !important;
    line-height: 1.4 !important;
}
.cd-empty {
    text-align: center;
    padding: 1.85rem 1rem 0.45rem 1rem;
}
.cd-empty h2 {
    margin: 0;
    font-size: 1.7rem;
    font-weight: 600;
    letter-spacing: -0.03em;
}
.cd-empty p {
    margin: 0.4rem auto 0 auto;
    max-width: 520px;
    font-size: 0.9rem;
    line-height: 1.45;
    color: var(--body-text-color-subdued);
}
#cd-composer-shell {
    border-radius: 26px !important;
    border: 1px solid var(--border-color-primary) !important;
    background: var(--block-background-fill) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05) !important;
    padding: 0.25rem 0.5rem !important;
    margin-top: 0.3rem !important;
    gap: 0 !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
#cd-composer-shell:focus-within {
    border-color: var(--neutral-400) !important;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.09) !important;
}
#cd-voice-drawer {
    flex-direction: column !important;
    align-items: stretch !important;
    border-bottom: 1px solid var(--border-color-primary) !important;
    padding: 0.3rem 0.45rem 0.5rem 0.45rem !important;
    margin-bottom: 0.2rem !important;
    gap: 0.25rem !important;
    background: transparent !important;
}
.cd-voice-cap {
    font-size: 0.78rem;
    color: var(--body-text-color-subdued);
    padding: 0 0.2rem;
}
#cd-composer-row {
    display: flex !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    gap: 0.35rem !important;
    padding: 0.05rem 0.1rem !important;
    background: transparent !important;
    border: none !important;
}
#cd-composer-row > .form,
#cd-composer-shell > .form {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#cd-mic-btn,
#cd-send-btn {
    flex: 0 0 auto !important;
    width: 36px !important;
    height: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    padding: 0 !important;
    border-radius: 999px !important;
    box-shadow: none !important;
    position: relative !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}
#cd-mic-btn {
    border: 1px solid transparent !important;
    background: transparent !important;
    color: var(--body-text-color) !important;
}
#cd-mic-btn:hover {
    background: var(--background-fill-secondary) !important;
    border-color: var(--border-color-primary) !important;
}
#cd-mic-btn::before {
    content: "";
    width: 18px;
    height: 18px;
    display: block;
    background-color: var(--body-text-color);
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z'/%3E%3Cpath d='M19 10v2a7 7 0 0 1-14 0v-2'/%3E%3Cline x1='12' x2='12' y1='19' y2='22'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z'/%3E%3Cpath d='M19 10v2a7 7 0 0 1-14 0v-2'/%3E%3Cline x1='12' x2='12' y1='19' y2='22'/%3E%3C/svg%3E");
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}
#cd-send-btn {
    border: none !important;
    background: var(--button-primary-background-fill) !important;
    color: var(--button-primary-text-color) !important;
}
#cd-send-btn:hover:not(:disabled) {
    background: var(--button-primary-background-fill-hover) !important;
}
#cd-send-btn::before {
    content: "";
    width: 17px;
    height: 17px;
    display: block;
    background-color: var(--button-primary-text-color);
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.25' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 19V5'/%3E%3Cpath d='m5 12 7-7 7 7'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.25' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 19V5'/%3E%3Cpath d='m5 12 7-7 7 7'/%3E%3C/svg%3E");
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}
#cd-composer {
    flex: 1 1 auto !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
#cd-composer .full-container {
    padding: 0.1rem 0.15rem !important;
    border: none !important;
}
#cd-composer .input-wrapper {
    background: transparent !important;
    padding: 0.15rem 0.25rem !important;
}
#cd-composer .input-row {
    align-items: center !important;
}
#cd-composer .microphone-button,
#cd-composer .icon-button,
#cd-composer .submit-button,
#cd-composer .stop-button {
    border-radius: 999px !important;
}
#cd-composer .submit-button {
    background: var(--button-primary-background-fill) !important;
    color: var(--button-primary-text-color) !important;
}
#cd-composer .submit-button:hover:not(:disabled) {
    background: var(--button-primary-background-fill-hover) !important;
}
#cd-asr {
    font-size: 0.8rem !important;
    opacity: 0.85;
    padding: 0.25rem 0.85rem 0 0.85rem !important;
}
#cd-voice {
    width: 100% !important;
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
}
#cd-voice .wrap,
#cd-voice .empty {
    min-height: 44px !important;
    padding: 0.2rem 0.35rem !important;
    background: transparent !important;
    border: none !important;
}
#cd-hint {
    text-align: center;
    padding: 0.28rem 0.5rem 0 0.5rem !important;
}
.cd-hint-text {
    font-size: 0.77rem;
    color: var(--body-text-color-subdued);
    opacity: 0.82;
}
@media (max-width: 640px) {
    .gradio-container {
        padding: 0.5rem 0.75rem !important;
    }
    .cd-badge {
        display: none;
    }
    #cd-chat .examples {
        grid-template-columns: minmax(0, 1fr) !important;
    }
    #cd-chat .user-row.bubble {
        max-width: 92% !important;
    }
}
"""

UI_LOCALE_DATA: Dict[str, Dict[str, Any]] = {
    "Auto": {
        "heading": "How can I help?",
        "subtitle": "Ask about 2026 ZIT bursary deadlines, documents, eligibility, or fees.",
        "placeholder": "Ask a bursary question in English or Nigerian Pidgin...",
        "voice_cap": "Voice note — record, speak clearly, then stop to insert",
        "hint": "Type a question, click a sample above, or use the microphone on the right.",
        "examples": [
            {"text": "When does the 2026 bursary close?"},
            {"text": "Which paper I need carry apply?"},
        ],
    },
    "English": {
        "heading": "How can I help?",
        "subtitle": "Ask about 2026 ZIT bursary deadlines, documents, eligibility, or fees.",
        "placeholder": "Ask a bursary question in English...",
        "voice_cap": "Voice note — record, speak clearly, then stop to insert",
        "hint": "Type a question, click a sample above, or use the microphone on the right.",
        "examples": [
            {"text": "When does the 2026 bursary close?"},
            {"text": "What documents are required to apply?"},
        ],
    },
    "Nigerian Pidgin": {
        "heading": "How I fit help you?",
        "subtitle": "Ask about 2026 ZIT bursary closing date, papers, eligibility, or fees.",
        "placeholder": "Ask bursary question for Nigerian Pidgin...",
        "voice_cap": "Voice note — press Record, talk well, then Stop to write am",
        "hint": "Type question, pick sample above, or use mic button on the right.",
        "examples": [
            {"text": "When 2026 bursary go close?"},
            {"text": "Which paper I need carry apply?"},
        ],
    },
    "Hausa": {
        "heading": "Ta yaya zan taimaka?",
        "subtitle": "Tambayi game da wa'adi, takardu, cancanta, ko kudaden bursary na 2026.",
        "placeholder": "Yi tambayar bursary da Hausa...",
        "voice_cap": "Sakon murya — danna Record, yi magana, sannan Stop",
        "hint": "Rubuta tambaya, zabi misali a sama, ko yi amfani da makirufo.",
        "examples": [
            {"text": "Yaushe tallafin bursary na 2026 zai rufe?"},
            {"text": "Wadanne takardu ake bukata don nema?"},
        ],
    },
    "Yoruba": {
        "heading": "Báwo ni mo ṣe lè ràn ọ́ lọ́wọ́?",
        "subtitle": "Beere nípa ọjọ́ ìparí, àwọn ìwé, ìtóye, tàbí owó búúsárì 2026.",
        "placeholder": "Beere ìbéèrè búúsárì ní Yorùbá...",
        "voice_cap": "Ohùn — tẹ Record, sọ̀rọ̀ kedere, kí o sì tẹ Stop",
        "hint": "Kọ ìbéèrè, yan àpẹẹrẹ lókè, tàbí lo bọtìnì ohùn.",
        "examples": [
            {"text": "Ìgbà wo ni búúsárì 2026 máa parí?"},
            {"text": "Àwọn ìwé wo ni a nílò fún ìforúkọsílẹ̀?"},
        ],
    },
    "Igbo": {
        "heading": "Kedu ka m ga-esi nyere gị aka?",
        "subtitle": "Jụọ maka ụbọchị mmechi, akwụkwọ, ntozu, ma ọ bụ ụgwọ bursary 2026.",
        "placeholder": "Jụọ ajụjụ bursary n'Igbo...",
        "voice_cap": "Olu — pịa Record, kwuo nke ọma, wee pịa Stop",
        "hint": "Dee ajụjụ, họrọ ihe atụ n'elu, ma ọ bụ jiri igwe okwu.",
        "examples": [
            {"text": "Kedu mgbe bursary 2026 ga-emechi?"},
            {"text": "Kedu akwụkwọ dị mkpa maka itinye akwụkwọ?"},
        ],
    },
    "French": {
        "heading": "Comment puis-je vous aider ?",
        "subtitle": "Questions sur les délais, documents, conditions ou frais de la bourse ZIT 2026.",
        "placeholder": "Posez votre question en français...",
        "voice_cap": "Note vocale — appuyez sur Record, parlez, puis Stop",
        "hint": "Écrivez une question, choisissez un exemple ou utilisez le micro.",
        "examples": [
            {"text": "Quand clôture la bourse ZIT 2026 ?"},
            {"text": "Quels documents sont requis pour postuler ?"},
        ],
    },
}


def _locale_bundle(reply_language: Optional[str]) -> Dict[str, Any]:
    return UI_LOCALE_DATA.get(reply_language or "Auto", UI_LOCALE_DATA["Auto"])


def _format_empty_placeholder(reply_language: Optional[str]) -> str:
    bundle = _locale_bundle(reply_language)
    return f"<div class='cd-empty'><h2>{bundle['heading']}</h2><p>{bundle['subtitle']}</p></div>"


UI_EMPTY_PLACEHOLDER = _format_empty_placeholder("Auto")
STARTER_PROMPTS = UI_LOCALE_DATA["Auto"]["examples"]

_STARTER_BY_DISPLAY = {
    "Deadline & documents": "I fit still apply on 12 June 2026? Which paper I need carry?",
    "CGPA eligibility": "I am a 300-level Engineering student with 2.35 CGPA and no external scholarship. Am I eligible?",
    "Lost ID replacement fee": "If my ZIT Student ID card don loss, how much I go pay for replacement?",
    "Off-campus hostel refund": "Does the bursary office refund hostel accommodation fees during industrial training?",
}


def available_language_choices() -> List[str]:
    if get_hf_token():
        return [*LANGUAGE_MODE_CHOICES, *TRANSLATION_LANGUAGE_CHOICES]
    return list(LANGUAGE_MODE_CHOICES)


def _resolve_reply_language(query: str, reply_language: str) -> str:
    if reply_language in LANGUAGE_CHOICES or reply_language in TRANSLATION_LANGUAGE_CHOICES:
        return reply_language
    return detect_language_hint(query)


def _clean_display_text(text: str) -> str:
    return _INLINE_CITATION_RE.sub("", text).strip()


def handle_transcribe(
    audio_filepath: str,
    allow_zerogpu_cuda: bool = False,
    delete_after: bool = True,
) -> Tuple[str, str]:
    transcriber = get_transcriber(allow_zerogpu_cuda=allow_zerogpu_cuda)
    transcript, status_msg, had_error = transcriber.transcribe(audio_filepath, delete_after=delete_after)
    if not had_error and transcript:
        return transcript, ""
    if "silent" in status_msg.lower() or "short" in status_msg.lower():
        return "", "No speech detected — try again or type your question."
    return transcript, status_msg


def _format_answer_markdown(resp) -> str:
    lines = [_clean_display_text(resp.grounded.answer)]
    if resp.grounded.next_steps:
        lines.append("\n**Next steps**")
        lines.extend(f"- {_clean_display_text(step)}" for step in resp.grounded.next_steps)
    if resp.grounded.missing_information and resp.grounded.missing_information.lower() != "none":
        lines.append(f"\n> **Not covered:** {_clean_display_text(resp.grounded.missing_information)}")
    if resp.grounded.citation_warnings and not resp.grounded.cited_passage_ids:
        lines.append(f"\n*{'; '.join(resp.grounded.citation_warnings)}*")
    return "\n".join(lines)


def _format_sources_markdown(resp) -> str:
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
        lines.append("**Updates**")
        lines.extend(f"- {note}" for note in resp.amendment_notes)
    return "\n".join(lines)


def _extract_audio_path(file_item: Any) -> Optional[str]:
    if isinstance(file_item, dict):
        return file_item.get("path")
    if isinstance(file_item, str):
        return file_item
    return getattr(file_item, "path", None)


@spaces.GPU(duration=60)
def _run_gpu_transcribe(audio_filepath: str) -> Tuple[str, str]:
    return handle_transcribe(audio_filepath, allow_zerogpu_cuda=True, delete_after=False)


def _transcribe_with_fallback(audio_filepath: str) -> Tuple[str, str]:
    try:
        try:
            transcript, status_msg = _run_gpu_transcribe(audio_filepath)
            if transcript:
                return transcript, status_msg
        except Exception:
            logger.warning("ZeroGPU audio worker unavailable; falling back to CPU Whisper.", exc_info=True)
        return handle_transcribe(audio_filepath, allow_zerogpu_cuda=False, delete_after=False)
    finally:
        if audio_filepath:
            Path(audio_filepath).unlink(missing_ok=True)


def handle_composer_audio(
    payload: Optional[Dict[str, Any]],
    voice_cache: Optional[Dict[str, str]] = None,
):
    if not payload or not payload.get("files"):
        return gr.skip(), gr.skip(), gr.skip()
    audio_path = _extract_audio_path(payload["files"][0])
    if not audio_path:
        return gr.skip(), gr.skip(), gr.skip()
    transcript, status_msg = _transcribe_with_fallback(audio_path)
    existing_text = (payload.get("text") or "").strip()
    merged = f"{existing_text} {transcript}".strip() if existing_text and transcript else (transcript or existing_text)
    updated_cache = dict(voice_cache or {})
    if transcript:
        updated_cache[audio_path] = transcript
    return (
        gr.update(value={"text": merged, "files": []}),
        gr.update(value=f"*{status_msg}*" if status_msg else "", visible=bool(status_msg)),
        updated_cache,
    )


def handle_voice_record(
    audio_filepath: Optional[str],
    payload: Optional[Union[Dict[str, Any], str]] = None,
):
    if not audio_filepath:
        return gr.skip(), gr.skip(), gr.skip()
    transcript, status_msg = _transcribe_with_fallback(audio_filepath)
    if isinstance(payload, dict):
        existing_text = (payload.get("text") or "").strip()
        existing_files = list(payload.get("files") or [])
    else:
        existing_text = (payload or "").strip()
        existing_files = []
    merged = f"{existing_text} {transcript}".strip() if existing_text and transcript else (transcript or existing_text)
    return (
        gr.update(value={"text": merged, "files": existing_files}),
        None,
        gr.update(value=f"*{status_msg}*" if status_msg else "", visible=bool(status_msg)),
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
    resolved_language = _resolve_reply_language(query, reply_language)
    try:
        resp = answer_question(
            query=query,
            reply_language=resolved_language,
            classifier_choice=classifier_choice,
            response_mode=response_mode,
        )
        if resp.top_passages:
            cited_label = ", ".join(resp.grounded.cited_passage_ids) if resp.grounded.cited_passage_ids else "No direct match"
            messages.append(
                {
                    "role": "assistant",
                    "content": _format_sources_markdown(resp),
                    "metadata": {
                        "title": f"Sources · {cited_label}",
                        "duration": round(resp.total_latency_ms / 1000.0, 2),
                        "status": "done",
                    },
                }
            )
        messages.append({"role": "assistant", "content": _format_answer_markdown(resp)})
    except Exception:
        logger.exception("Failed to process CampusMind chat turn")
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
    voice_cache: Optional[Dict[str, str]] = None,
):
    if isinstance(payload, dict):
        text_part = (payload.get("text") or "").strip()
        files = payload.get("files") or []
        if files:
            audio_path = _extract_audio_path(files[0])
            if audio_path:
                cached = (voice_cache or {}).get(audio_path, "")
                if cached:
                    transcript, status_msg = cached, ""
                else:
                    transcript, status_msg = _transcribe_with_fallback(audio_path)
                if not transcript:
                    return (
                        list(history or []),
                        {"text": text_part, "files": []},
                        gr.update(value=f"*{status_msg}*", visible=True),
                    )
                if transcript not in text_part:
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


def _extract_selected_example(evt: gr.SelectData) -> str:
    if isinstance(evt.value, dict):
        raw_val = evt.value.get("text") or evt.value.get("display_text") or ""
    else:
        raw_val = str(evt.value or "")
    return _STARTER_BY_DISPLAY.get(raw_val, raw_val).strip()


def _submit_selected_example(
    query: str,
    history: Optional[List[Dict[str, Any]]],
    reply_language: str,
    classifier_choice: str,
    response_mode: str,
):
    clean = (query or "").strip()
    if not clean:
        return list(history or []), gr.update(value="", visible=False)
    updated = _append_turn(history, clean, reply_language, classifier_choice, response_mode)
    return updated, gr.update(value="", visible=False)


def handle_example_select(
    history: Optional[List[Dict[str, Any]]],
    reply_language: str,
    classifier_choice: str,
    response_mode: str,
    evt: gr.SelectData,
):
    query = _extract_selected_example(evt)
    return _submit_selected_example(query, history, reply_language, classifier_choice, response_mode)


def handle_clear():
    return [], {"text": "", "files": []}, gr.update(value="", visible=False)


def _toggle_voice_drawer(is_open: bool):
    next_open = not bool(is_open)
    return next_open, gr.update(visible=next_open)


def handle_language_change(reply_language: str):
    bundle = _locale_bundle(reply_language)
    return (
        gr.update(
            examples=[dict(item) for item in bundle["examples"]],
            placeholder=_format_empty_placeholder(reply_language),
        ),
        gr.update(placeholder=bundle["placeholder"]),
        gr.update(value=f"<div class='cd-voice-cap'>{bundle['voice_cap']}</div>"),
        gr.update(value=f"<div class='cd-hint-text'>{bundle['hint']}</div>"),
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE, fill_height=True) as demo:
        clf_state = gr.State(value=DEFAULT_DEPLOYED_CLASSIFIER)
        mode_state = gr.State(value=DEFAULT_RESPONSE_MODE)
        voice_cache_state = gr.State(value={})
        selected_example_state = gr.State(value="")
        voice_open_state = gr.State(value=False)

        with gr.Row(elem_id="cd-topbar"):
            gr.HTML(
                f"<div class='cd-brand-wrap'><span class='cd-title'>{APP_TITLE}</span><span class='cd-badge'>ZIT Bursary</span></div>",
                elem_id="cd-brand",
            )
            reply_lang = gr.Dropdown(
                choices=available_language_choices(),
                value="Auto",
                filterable=False,
                show_label=False,
                container=False,
                interactive=True,
                scale=0,
                min_width=140,
                elem_id="cd-lang",
            )
            clear_btn = gr.Button(
                "New chat",
                variant="secondary",
                size="sm",
                scale=0,
                min_width=88,
                elem_id="cd-clear",
            )

        chatbot = gr.Chatbot(
            value=[],
            placeholder=UI_EMPTY_PLACEHOLDER,
            examples=STARTER_PROMPTS,
            container=False,
            scale=1,
            height="58vh",
            min_height=280,
            max_height="68vh",
            layout="bubble",
            group_consecutive_messages=True,
            buttons=["copy"],
            show_label=False,
            elem_id="cd-chat",
        )

        with gr.Column(elem_id="cd-composer-shell"):
            with gr.Row(visible=False, elem_id="cd-voice-drawer") as voice_drawer:
                voice_cap_html = gr.HTML(f"<div class='cd-voice-cap'>{UI_LOCALE_DATA['Auto']['voice_cap']}</div>")
                voice_recorder = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    show_label=False,
                    container=False,
                    editable=False,
                    buttons=[],
                    elem_id="cd-voice",
                )
            with gr.Row(elem_id="cd-composer-row"):
                composer = gr.MultimodalTextbox(
                    sources=["upload"],
                    file_types=["audio", ".webm", ".wav", ".mp3", ".ogg", ".m4a"],
                    file_count="single",
                    interactive=True,
                    container=False,
                    scale=1,
                    lines=1,
                    max_lines=6,
                    placeholder=UI_LOCALE_DATA["Auto"]["placeholder"],
                    show_label=False,
                    submit_btn=False,
                    elem_id="cd-composer",
                )
                mic_toggle_btn = gr.Button(
                    "",
                    variant="secondary",
                    size="sm",
                    scale=0,
                    min_width=36,
                    elem_id="cd-mic-btn",
                )
                send_btn = gr.Button(
                    "",
                    variant="primary",
                    size="sm",
                    scale=0,
                    min_width=36,
                    elem_id="cd-send-btn",
                )
        hint_html = gr.HTML(
            f"<div class='cd-hint-text'>{UI_LOCALE_DATA['Auto']['hint']}</div>",
            elem_id="cd-hint",
        )
        asr_notice = gr.Markdown(value="", visible=False, elem_id="cd-asr")

        reply_lang.change(
            fn=handle_language_change,
            inputs=[reply_lang],
            outputs=[chatbot, composer, voice_cap_html, hint_html],
            queue=False,
            api_name=False,
        )

        mic_toggle_btn.click(
            fn=_toggle_voice_drawer,
            inputs=[voice_open_state],
            outputs=[voice_open_state, voice_drawer],
            queue=False,
            api_name=False,
        )
        voice_recorder.stop_recording(
            fn=handle_voice_record,
            inputs=[voice_recorder, composer],
            outputs=[composer, voice_recorder, asr_notice],
            api_name=False,
        ).then(
            fn=lambda: (False, gr.update(visible=False)),
            inputs=None,
            outputs=[voice_open_state, voice_drawer],
            queue=False,
            api_name=False,
        )
        composer.submit(
            fn=handle_chat_submit,
            inputs=[composer, chatbot, reply_lang, clf_state, mode_state, voice_cache_state],
            outputs=[chatbot, composer, asr_notice],
            api_name="handle_chat_submit",
        ).then(
            fn=lambda: {},
            inputs=None,
            outputs=[voice_cache_state],
            api_name=False,
        )
        send_btn.click(
            fn=handle_chat_submit,
            inputs=[composer, chatbot, reply_lang, clf_state, mode_state, voice_cache_state],
            outputs=[chatbot, composer, asr_notice],
            api_name=False,
        ).then(
            fn=lambda: {},
            inputs=None,
            outputs=[voice_cache_state],
            api_name=False,
        )
        chatbot.example_select(
            fn=_extract_selected_example,
            inputs=None,
            outputs=[selected_example_state],
            queue=False,
            api_name=False,
        ).then(
            fn=_submit_selected_example,
            inputs=[selected_example_state, chatbot, reply_lang, clf_state, mode_state],
            outputs=[chatbot, asr_notice],
            api_name=False,
        )
        clear_btn.click(
            fn=handle_clear,
            inputs=None,
            outputs=[chatbot, composer, asr_notice],
            api_name=False,
        ).then(
            fn=lambda: ({}, None, False, gr.update(visible=False)),
            inputs=None,
            outputs=[voice_cache_state, voice_recorder, voice_open_state, voice_drawer],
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
    demo.queue(default_concurrency_limit=4, max_size=64)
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
