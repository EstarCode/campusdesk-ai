import json
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import GOLD_ANSWERS_PATH, _load_dotenv
from src.evaluation.metrics import compute_aggregates
from src.generation.answer_generator import extract_json_block
from src.pipeline.query_planner import plan_query
from src.retrieval.reranker import rerank_passages
from src.speech.transcription import SpeechTranscriber


def test_query_planner_splits_multipart_and_detects_pidgin():
    qp = plan_query("I fit still apply on 12 June? Which paper I need carry?")
    assert qp.is_multipart is True
    assert len(qp.subqueries) >= 2
    assert qp.detected_language_hint == "Nigerian Pidgin"

    single = plan_query("Which day bursary portal go open make student start apply?")
    assert single.is_multipart is False
    assert len(single.subqueries) == 1
    assert single.detected_language_hint == "Nigerian Pidgin"


def test_dotenv_loader_and_empty_reranker(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("CAMPUSMIND_TEST_VAR=hello_world\n# comment\n", encoding="utf-8")
    monkeypatch.delenv("CAMPUSMIND_TEST_VAR", raising=False)
    _load_dotenv(env_file)
    import os
    assert os.environ["CAMPUSMIND_TEST_VAR"] == "hello_world"
    assert rerank_passages([], [], []) == []


def test_deployment_server_binding_and_hf_space_downloads(monkeypatch):
    import importlib
    import app as app_mod
    import src.config as cfg_mod

    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("GRADIO_SERVER_NAME", raising=False)
    monkeypatch.delenv("GRADIO_SERVER_PORT", raising=False)
    assert app_mod.resolve_server_binding() == ("127.0.0.1", 7860)

    monkeypatch.setenv("PORT", "8080")
    assert app_mod.resolve_server_binding() == ("0.0.0.0", 8080)

    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setenv("SPACE_ID", "Estarcode/campusmind-ai")
    assert app_mod.resolve_server_binding() == ("0.0.0.0", 7860)

    monkeypatch.delenv("CAMPUSMIND_ALLOW_MODEL_DOWNLOADS", raising=False)
    monkeypatch.delenv("CAMPUSDESK_ALLOW_MODEL_DOWNLOADS", raising=False)
    importlib.reload(cfg_mod)
    assert cfg_mod.ALLOW_MODEL_DOWNLOADS is True

    monkeypatch.setenv("CAMPUSMIND_ALLOW_MODEL_DOWNLOADS", "0")
    importlib.reload(cfg_mod)
    assert cfg_mod.ALLOW_MODEL_DOWNLOADS is False

    monkeypatch.setenv("SPACES_ZERO_GPU", "true")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert cfg_mod.resolve_torch_device(allow_zerogpu_cuda=False) == "cpu"
    assert cfg_mod.resolve_torch_device(allow_zerogpu_cuda=True) == "cuda"

    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("CAMPUSMIND_ALLOW_MODEL_DOWNLOADS", raising=False)
    importlib.reload(cfg_mod)


def test_chat_ui_submit_example_and_clear():
    from app import build_demo, handle_chat_submit, handle_clear, handle_example_select, handle_language_change

    demo = build_demo()
    assert type(demo).__name__ == "Blocks"
    cfg = demo.get_config_file()
    deps = cfg.get("dependencies", [])
    by_eid = {c.get("props", {}).get("elem_id"): c for c in cfg.get("components", []) if c.get("props", {}).get("elem_id")}
    change_targets = [tuple(t) for d in deps for t in d.get("targets", []) if t[1] == "change"]
    assert (by_eid["cd-composer"]["id"], "change") not in change_targets
    assert (by_eid["cd-lang"]["id"], "change") in change_targets
    ex_deps = [d for d in deps if any(t[1] == "example_select" for t in d.get("targets", []))]
    assert ex_deps and ex_deps[0].get("inputs") == []
    assert len(by_eid["cd-chat"]["props"].get("examples", [])) == 2
    cb_upd, comp_upd, vcap_upd, hint_upd = handle_language_change("French")
    assert len(cb_upd["examples"]) == 2
    assert cb_upd["examples"][0]["text"] != by_eid["cd-chat"]["props"]["examples"][0]["text"]
    assert "français" in comp_upd["placeholder"].lower()
    assert "Record" in vcap_upd["value"] and hint_upd["value"]
    hist, comp, notice = handle_chat_submit(
        {"text": "I fit still apply on 12 June 2026? Which paper I need carry?", "files": []},
        [],
        "Nigerian Pidgin",
        "encoder",
        "verified",
    )
    assert len(hist) == 3
    assert hist[0]["role"] == "user"
    assert hist[1]["metadata"]["status"] == "done"
    assert "10 June 2026" in hist[2]["content"]
    assert comp == {"text": "", "files": []}
    assert notice["visible"] is False

    class _FakeEvt:
        value = {"text": "How much is the online bursary application processing fee?"}

    hist_ex, notice_ex = handle_example_select(hist, "English", "encoder", "verified", _FakeEvt())
    assert len(hist_ex) == 6
    assert "N09-R01" in hist_ex[4]["metadata"]["title"]
    assert notice_ex["visible"] is False

    clr_hist, clr_comp, clr_notice = handle_clear()
    assert clr_hist == [] and clr_comp == {"text": "", "files": []} and clr_notice["visible"] is False

    auto_hist, _, _ = handle_chat_submit(
        {"text": "How much is the online bursary application processing fee?", "files": []},
        [],
        "Auto",
        "encoder",
        "verified",
    )
    assert len(auto_hist) == 3
    assert "N09-R01" in auto_hist[1]["metadata"]["title"]
    assert "[N09-R01]" not in auto_hist[2]["content"]
    assert "Free" in auto_hist[2]["content"] or "NGN 0" in auto_hist[2]["content"]

    class _DisplayOnlyEvt:
        value = {"display_text": "CGPA eligibility"}

    disp_hist, _ = handle_example_select([], "Auto", "encoder", "verified", _DisplayOnlyEvt())
    assert len(disp_hist) == 3
    assert "N04-P01" in disp_hist[1]["metadata"]["title"]


def test_heldout_pair_distribution():
    pairs = json.loads(GOLD_ANSWERS_PATH.read_text(encoding="utf-8"))
    assert len(pairs) == 12
    cats = pd.Series([p["category"] for p in pairs]).value_counts().to_dict()
    assert cats == {
        "direct": 5,
        "two_source": 3,
        "partly_answerable": 2,
        "unanswerable": 2,
    }


def test_json_block_extractor():
    fenced = '```json\n{"answer": "No [N02-P01].", "next_steps": [], "missing_information": "None", "cited_passage_ids": ["N02-P01"]}\n```'
    parsed = extract_json_block(fenced)
    assert parsed is not None
    assert parsed["cited_passage_ids"] == ["N02-P01"]


def test_speech_privacy_deletes_temp_audio_and_handles_silence(tmp_path: Path):
    silent_wav = tmp_path / "silent_test.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

    dummy = SpeechTranscriber.__new__(SpeechTranscriber)
    transcript, msg, fallback = dummy.transcribe(str(silent_wav), delete_after=True)
    assert transcript == ""
    assert fallback is True
    assert "silent" in msg.lower()
    assert not silent_wav.exists()


def test_pidgin_asr_negation_repair():
    from src.speech.transcription import repair_pidgin_negation

    assert repair_pidgin_negation("if deadline don't pass") == "if deadline don pass"
    assert repair_pidgin_negation("check if deadline don pass") == "check if deadline don pass"
    assert repair_pidgin_negation("I don't have my ID") == "I don't have my ID"
    assert repair_pidgin_negation("I don't pass the exam") == "I don't pass the exam"


def test_audio_fallback_cleans_temp_file_on_gpu_error(tmp_path: Path, monkeypatch):
    import gradio as gr
    import app as app_mod

    for exc_cls in (RuntimeError, gr.Error):
        temp_wav = tmp_path / f"voice_{exc_cls.__name__}.wav"
        temp_wav.write_bytes(b"RIFF")
        monkeypatch.setattr(app_mod, "_run_gpu_transcribe", lambda _p, _e=exc_cls: (_ for _ in ()).throw(_e("No CUDA GPUs")))
        monkeypatch.setattr(app_mod, "handle_transcribe", lambda _p, allow_zerogpu_cuda=False, delete_after=True: ("What is the deadline?", ""))

        transcript, notice = app_mod._transcribe_with_fallback(str(temp_wav))
        assert transcript == "What is the deadline?"
        assert notice == ""
        assert not temp_wav.exists()


def test_audio_loader_ffmpeg_fallback_for_webm(tmp_path: Path, monkeypatch):
    import io
    import types
    import soundfile as sf

    fake_webm = tmp_path / "mic_note.webm"
    fake_webm.write_bytes(b"WEBM")
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    real_sf_read = sf.read

    def _sf_read(target, *args, **kwargs):
        if isinstance(target, (str, Path)):
            raise RuntimeError("libsndfile cannot decode webm")
        return real_sf_read(target, *args, **kwargs)

    monkeypatch.setattr("src.speech.transcription.sf.read", _sf_read)
    monkeypatch.setattr("src.speech.transcription.shutil.which", lambda _cmd: "ffmpeg")
    monkeypatch.setattr(
        "src.speech.transcription.subprocess.run",
        lambda *args, **kwargs: types.SimpleNamespace(stdout=wav_bytes),
    )

    arr, sr = SpeechTranscriber.load_audio_16k(fake_webm)
    assert sr == 16000
    assert len(arr) == 1600


def test_voice_record_writes_transcript_into_composer(monkeypatch):
    import app as app_mod

    monkeypatch.setattr(app_mod, "_transcribe_with_fallback", lambda _p: ("When does the bursary close?", ""))
    comp_upd, mic_val, notice_upd = app_mod.handle_voice_record("fake.wav", {"text": "Hi,", "files": []})
    assert comp_upd["value"] == {"text": "Hi, When does the bursary close?", "files": []}
    assert mic_val is None
    assert notice_upd["visible"] is False

    demo = app_mod.build_demo()
    cfg = demo.get_config_file()
    deps = cfg.get("dependencies", [])
    by_eid = {c.get("props", {}).get("elem_id"): c for c in cfg.get("components", []) if c.get("props", {}).get("elem_id")}
    assert by_eid["cd-mic-btn"]["props"].get("value") == ""
    assert by_eid["cd-send-btn"]["props"].get("value") == ""
    assert by_eid["cd-composer"]["props"].get("submit_btn") is False
    assert any(tuple(t) == (by_eid["cd-mic-btn"]["id"], "click") for d in deps for t in d.get("targets", []))
    assert any(t[1] == "stop_recording" for d in deps for t in d.get("targets", []))
    assert any(tuple(t) == (by_eid["cd-send-btn"]["id"], "click") for d in deps for t in d.get("targets", []))
    for loc_cfg in app_mod.UI_LOCALE_DATA.values():
        assert len(loc_cfg["examples"]) == 2
        assert all(len(item["text"]) <= 65 for item in loc_cfg["examples"])
    is_open, drawer_upd = app_mod._toggle_voice_drawer(False)
    assert is_open is True and drawer_upd["visible"] is True
    is_open2, drawer_upd2 = app_mod._toggle_voice_drawer(True)
    assert is_open2 is False and drawer_upd2["visible"] is False


def test_metric_recomputation_rejects_matching_wrong_answers():
    pairs = json.loads(GOLD_ANSWERS_PATH.read_text(encoding="utf-8"))
    fake_records = []
    for pair in pairs:
        for lang, key in [("English", "english_prompt"), ("Nigerian Pidgin", "pidgin_prompt")]:
            is_accurate = pair["pair_id"] != "P11"
            fake_records.append(
                {
                    "pair_id": pair["pair_id"],
                    "category": pair["category"],
                    "language": lang,
                    "prompt": pair[key],
                    "required_passage_ids": pair["required_passage_ids"],
                    "top3_passage_ids": pair["required_passage_ids"],
                    "human_judgement": {
                        "supported_answer": is_accurate,
                        "handling_unknowns_ok": is_accurate,
                        "facts_and_dates_accurate": is_accurate,
                    },
                }
            )
    agg = compute_aggregates(fake_records)
    assert agg["metrics"]["consistency_across_languages"]["count"] == 11
    assert agg["metrics"]["consistency_across_languages"]["denominator"] == 12
    assert agg["metrics"]["handling_unknowns"]["denominator"] == 8
    assert agg["metrics"]["supported_answers"]["denominator"] == 20


def test_conversational_turns_and_greeting_prefixed_queries():
    from app import handle_chat_submit
    from src.pipeline.orchestrator import answer_question

    resp_hello = answer_question("hello", reply_language="English", response_mode="verified")
    assert resp_hello.top_passages == []
    assert resp_hello.grounded.cited_passage_ids == []
    assert resp_hello.grounded.citation_warnings == []
    assert "campusmind ai" in resp_hello.grounded.answer.lower()

    resp_pidgin = answer_question("How far", reply_language="Nigerian Pidgin", response_mode="verified")
    assert resp_pidgin.top_passages == []
    assert "wetin you wan ask" in resp_pidgin.grounded.answer.lower()

    resp_thanks = answer_question("thank you very much!", reply_language="English", response_mode="verified")
    assert resp_thanks.top_passages == []
    assert "welcome" in resp_thanks.grounded.answer.lower()

    resp_help = answer_question("What can you do?", reply_language="English", response_mode="verified")
    assert resp_help.top_passages == []
    assert "bursary" in resp_help.grounded.answer.lower()

    resp_mixed = answer_question(
        "Hello, when does the 2026 bursary close?",
        reply_language="English",
        response_mode="verified",
    )
    assert "10 June 2026" in resp_mixed.grounded.answer
    assert "N02-P01" in resp_mixed.grounded.cited_passage_ids
    assert resp_mixed.grounded.missing_information == "None"

    resp_desk = answer_question("Where is the helpdesk?", reply_language="English", response_mode="verified")
    assert "Room 14" in resp_desk.grounded.answer
    assert "N07-P01" in resp_desk.grounded.cited_passage_ids

    resp_oos = answer_question(
        "Hello, what is the capital city of Nigeria?",
        reply_language="English",
        response_mode="verified",
    )
    assert resp_oos.grounded.cited_passage_ids == []
    assert resp_oos.grounded.missing_information != "None"

    ui_hist, _, ui_notice = handle_chat_submit({"text": "Hello!", "files": []}, [], "Auto", "encoder", "verified")
    assert len(ui_hist) == 2
    assert ui_hist[0]["role"] == "user"
    assert ui_hist[1]["role"] == "assistant"
    assert "campusmind ai" in ui_hist[1]["content"].lower()
    assert ui_notice["visible"] is False
