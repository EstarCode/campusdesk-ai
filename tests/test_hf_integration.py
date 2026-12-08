import json
import wave
from pathlib import Path

import numpy as np

from src.config import PASSAGES_PATH, get_hf_token
from src.document_processing.chunker import load_passages
from src.generation.answer_generator import HFInferenceGenerator, resolve_response_mode
from src.pipeline.orchestrator import answer_question
from src.schemas import RetrievedPassage
from src.speech.transcription import SpeechTranscriber


def _retrieved(passage, rank: int) -> RetrievedPassage:
    return RetrievedPassage(
        passage=passage,
        score=0.95 - (rank * 0.02),
        dense_score=0.9,
        lexical_score=0.9,
        intent_bonus=0.0,
        rank=rank,
    )


def _write_tone_wav(path: Path, seconds: float = 0.8) -> None:
    sr = 16000
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    samples = (0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_hf_config_and_ui_language_choices(monkeypatch):
    import app

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)
    assert get_hf_token() is None
    assert app.available_language_choices() == ["Auto", "English", "Nigerian Pidgin"]
    assert resolve_response_mode("hf") == "hf"

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    assert get_hf_token() == "hf_test_token"
    assert app.available_language_choices() == [
        "Auto",
        "English",
        "Nigerian Pidgin",
        "Hausa",
        "Yoruba",
        "Igbo",
        "French",
    ]


def test_hf_inference_generator_grounds_and_falls_back_on_hallucination(monkeypatch):
    passages = {p.passage_id: p for p in load_passages(PASSAGES_PATH)}
    top = [_retrieved(passages["N02-P01"], 1), _retrieved(passages["N01-P01"], 2)]
    gen = HFInferenceGenerator(model_id="Qwen/Qwen2.5-7B-Instruct")

    valid_json = json.dumps(
        {
            "answer": "No, applications closed on 10 June 2026 at 11:59 PM WAT [N02-P01].",
            "next_steps": ["Check the closing notice [N02-P01]."],
            "missing_information": "None",
            "cited_passage_ids": ["N02-P01"],
        }
    )
    monkeypatch.setattr("src.generation.answer_generator.chat_complete_hf", lambda **_: valid_json)
    ok_res = gen.generate(
        query="Can I apply on 12 June 2026?",
        reply_language="English",
        top_passages=top,
        amendment_notes=[],
    )
    assert ok_res.cited_passage_ids == ["N02-P01"]
    assert "10 June 2026" in ok_res.answer

    bad_json = json.dumps(
        {
            "answer": "Yes, apply using secret waiver [N99-P01].",
            "next_steps": [],
            "missing_information": "None",
            "cited_passage_ids": ["N99-P01"],
        }
    )
    monkeypatch.setattr("src.generation.answer_generator.chat_complete_hf", lambda **_: bad_json)
    safe_res = gen.generate(
        query="Can I apply on 12 June 2026?",
        reply_language="English",
        top_passages=top,
        amendment_notes=[],
    )
    assert "N99-P01" not in safe_res.cited_passage_ids
    assert safe_res.cited_passage_ids == ["N02-P01"]
    assert "No" in safe_res.answer

    monkeypatch.setattr("src.generation.answer_generator.chat_complete_hf", lambda **_: None)
    offline_res = gen.generate(
        query="Can I apply on 12 June 2026?",
        reply_language="English",
        top_passages=top,
        amendment_notes=[],
    )
    assert offline_res.cited_passage_ids == ["N02-P01"]


def test_hf_cloud_asr_and_local_fallback_with_privacy(tmp_path: Path, monkeypatch):
    wav_one = tmp_path / "cloud_ok.wav"
    _write_tone_wav(wav_one)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(
        "src.speech.transcription.transcribe_audio_hf",
        lambda path, model_id=None: "Can I apply on 12 June 2026?",
    )

    transcriber = SpeechTranscriber.__new__(SpeechTranscriber)
    transcriber.model_id = "openai/whisper-small"
    transcriber.hf_model_id = "openai/whisper-small"
    transcriber.use_hf_api = True
    transcriber.asr_pipe = lambda *a, **kw: {"text": "fallback text"}

    text, msg, err = transcriber.transcribe(str(wav_one), delete_after=True)
    assert text == "Can I apply on 12 June 2026?"
    assert "Hugging Face ASR" in msg
    assert err is False
    assert not wav_one.exists()

    wav_two = tmp_path / "cloud_fail.wav"
    _write_tone_wav(wav_two)
    monkeypatch.setattr("src.speech.transcription.transcribe_audio_hf", lambda path, model_id=None: None)
    text_fb, _, err_fb = transcriber.transcribe(str(wav_two), delete_after=True)
    assert text_fb == "fallback text"
    assert err_fb is False
    assert not wav_two.exists()


def test_multilingual_translation_pipeline_with_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    def fake_translate(text: str, target_language: str, preserve_citations: bool = False, model_id=None):
        if target_language == "English":
            return "Can I apply on 12 June 2026?"
        if target_language == "French":
            if "[N02-P01]" in text:
                return "Non, les candidatures ont ferme le 10 June 2026 [N02-P01]."
            return f"[FR] {text}"
        return text

    monkeypatch.setattr("src.pipeline.orchestrator.translate_text_hf", fake_translate)
    resp = answer_question(
        "Puis-je postuler le 12 juin 2026 ?",
        reply_language="French",
        response_mode="verified",
    )
    assert resp.reply_language == "French"
    assert resp.grounded.cited_passage_ids == ["N02-P01"]
    assert "10 June 2026" in resp.grounded.answer

