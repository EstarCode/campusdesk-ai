import logging
from typing import Dict, List, Optional

from huggingface_hub import InferenceClient

from src.config import HF_INFERENCE_ASR_MODEL_ID, HF_INFERENCE_GEN_MODEL_ID, get_hf_token

logger = logging.getLogger(__name__)


def chat_complete_hf(
    messages: List[Dict[str, str]],
    model_id: Optional[str] = None,
    max_tokens: int = 380,
    temperature: float = 0.0,
    timeout: float = 30.0,
) -> Optional[str]:
    token = get_hf_token()
    if not token:
        return None
    target_model = model_id or HF_INFERENCE_GEN_MODEL_ID
    try:
        client = InferenceClient(model=target_model, token=token, timeout=timeout)
        output = client.chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        choices = getattr(output, "choices", None) or []
        if not choices:
            return None
        msg = getattr(choices[0], "message", None)
        content = getattr(msg, "content", None) if msg is not None else None
        return content.strip() if isinstance(content, str) and content.strip() else None
    except Exception:
        logger.warning("HF Inference chat_completion failed for %s.", target_model, exc_info=True)
        return None


def transcribe_audio_hf(
    audio_path: str,
    model_id: Optional[str] = None,
    timeout: float = 30.0,
) -> Optional[str]:
    token = get_hf_token()
    if not token:
        return None
    target_model = model_id or HF_INFERENCE_ASR_MODEL_ID
    try:
        client = InferenceClient(token=token, timeout=timeout)
        res = client.automatic_speech_recognition(audio=audio_path, model=target_model)
        text = res.get("text") if isinstance(res, dict) else getattr(res, "text", None)
        return str(text).strip() if text and str(text).strip() else None
    except Exception:
        logger.warning("HF Inference ASR failed for %s.", target_model, exc_info=True)
        return None


def translate_text_hf(
    text: str,
    target_language: str,
    preserve_citations: bool = False,
    model_id: Optional[str] = None,
) -> Optional[str]:
    clean = (text or "").strip()
    if not clean or not get_hf_token():
        return None
    rule = (
        "Preserve all bracketed passage IDs like [N02-P01], dates, CGPA numbers, Naira (NGN) figures, and notice IDs verbatim. "
        if preserve_citations
        else "Preserve all dates, numbers, and proper nouns verbatim. "
    )
    messages = [
        {
            "role": "system",
            "content": (
                f"Translate the user text cleanly into natural {target_language}. "
                f"{rule}Return only the translation with no commentary."
            ),
        },
        {"role": "user", "content": clean},
    ]
    return chat_complete_hf(messages=messages, model_id=model_id, max_tokens=420, temperature=0.0)

