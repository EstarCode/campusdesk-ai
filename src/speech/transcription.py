import io
import logging
import re
import shutil
import subprocess
from math import gcd
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from src.config import (
    ALLOW_MODEL_DOWNLOADS,
    ASR_FALLBACK_MODEL_ID,
    ASR_MODEL_ID,
    HF_INFERENCE_ASR_MODEL_ID,
    get_hf_token,
    is_hf_asr_enabled,
    resolve_torch_device,
)
from src.generation.hf_client import transcribe_audio_hf

logger = logging.getLogger(__name__)

_PIDGIN_NEGATION_FIXES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(deadline|time)\s+don'?t\s+pass\b", re.IGNORECASE), r"\1 don pass"),
    (re.compile(r"\b(deadline|time)\s+don'?t\s+reach\b", re.IGNORECASE), r"\1 don reach"),
    (re.compile(r"\b(portal|office)\s+don'?t\s+close\b", re.IGNORECASE), r"\1 don close"),
)


def repair_pidgin_negation(transcript: str) -> str:
    text = transcript or ""
    for pattern, replacement in _PIDGIN_NEGATION_FIXES:
        text = pattern.sub(replacement, text)
    return text


class SpeechTranscriber:
    def __init__(self, model_id: str = ASR_MODEL_ID, allow_zerogpu_cuda: bool = True):
        self.model_id = model_id
        self.hf_model_id = HF_INFERENCE_ASR_MODEL_ID
        self.use_hf_api = is_hf_asr_enabled()
        self.device = resolve_torch_device(allow_zerogpu_cuda=allow_zerogpu_cuda)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = None
        self.model = None
        self.asr_pipe = None
        if not self.use_hf_api:
            self._ensure_local_pipe()

    def _ensure_local_pipe(self):
        if self.asr_pipe is not None:
            return self.asr_pipe
        local_only = not ALLOW_MODEL_DOWNLOADS
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=local_only)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id, dtype=self.dtype, local_files_only=local_only
            ).to(self.device)
        except Exception:
            logger.warning("Falling back from %s to %s for Whisper ASR.", self.model_id, ASR_FALLBACK_MODEL_ID)
            self.model_id = ASR_FALLBACK_MODEL_ID
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, local_files_only=local_only
            )
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id, dtype=self.dtype, local_files_only=local_only
            ).to(self.device)

        self.asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            device=0 if self.device == "cuda" else -1,
        )
        return self.asr_pipe

    @staticmethod
    def load_audio_16k(audio_path: Path) -> Tuple[np.ndarray, int]:
        try:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        except Exception:
            try:
                import miniaudio

                decoded = miniaudio.decode_file(
                    str(audio_path), output_format=miniaudio.SampleFormat.FLOAT32
                )
                sr = decoded.sample_rate
                arr = np.asarray(decoded.samples, dtype=np.float32)
                data = arr.reshape(-1, decoded.nchannels).mean(axis=1) if decoded.nchannels > 1 else arr
            except Exception as decode_err:
                ffmpeg_bin = shutil.which("ffmpeg")
                if not ffmpeg_bin:
                    raise RuntimeError(
                        "Unsupported audio container; install ffmpeg or upload WAV, MP3, FLAC, or OGG."
                    ) from decode_err
                proc = subprocess.run(
                    [ffmpeg_bin, "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
                    check=True,
                    capture_output=True,
                )
                data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)

        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != 16000 and len(data) > 0:
            g = gcd(sr, 16000)
            data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
            sr = 16000
        return data, sr

    def transcribe(
        self,
        audio_path: Optional[str],
        delete_after: bool = False,
    ) -> Tuple[str, str, bool]:
        if not audio_path:
            return "", "No audio captured. Please type your question below (text fallback).", True

        path_obj = Path(audio_path)
        try:
            if not path_obj.exists():
                return "", "Audio file was not found. Please type your question manually.", True

            audio_array, sr = self.load_audio_16k(path_obj)
            duration_s = len(audio_array) / float(sr)
            rms = float(np.sqrt(np.mean(np.square(audio_array)))) if len(audio_array) else 0.0

            if duration_s < 0.35 or rms < 1e-4:
                return (
                    "",
                    "Recording appears silent or too short (<0.35s). Review mic input or type your question manually.",
                    True,
                )

            hf_model_id = getattr(self, "hf_model_id", self.model_id)
            if getattr(self, "use_hf_api", False) and get_hf_token():
                remote_transcript = transcribe_audio_hf(str(path_obj), model_id=hf_model_id)
                if remote_transcript:
                    return (
                        repair_pidgin_negation(remote_transcript),
                        f"Transcribed ({duration_s:.1f}s) via Hugging Face ASR ({hf_model_id}).",
                        False,
                    )

            asr_pipe = getattr(self, "asr_pipe", None) or self._ensure_local_pipe()
            result = asr_pipe(
                {"array": audio_array, "sampling_rate": sr},
                generate_kwargs={"task": "transcribe", "language": "en"},
            )
            transcript = repair_pidgin_negation((result.get("text") or "").strip())
            if not transcript:
                return "", "ASR returned an empty transcript. Please use the text box fallback.", True

            return (
                transcript,
                f"Transcribed ({duration_s:.1f}s) using {self.model_id}. Please verify dates, numbers, and negation before submitting.",
                False,
            )
        except Exception as exc:
            logger.exception("Whisper transcription failed for %s", path_obj)
            return (
                "",
                f"Transcription failed ({type(exc).__name__}). Please type or edit your question in the text box below.",
                True,
            )
        finally:
            if delete_after and path_obj.exists():
                try:
                    path_obj.unlink()
                except OSError:
                    pass


_ASR_INSTANCES: Dict[Tuple[str, bool], SpeechTranscriber] = {}


def get_transcriber(
    model_id: str = ASR_MODEL_ID,
    allow_zerogpu_cuda: bool = True,
) -> SpeechTranscriber:
    key = (model_id, allow_zerogpu_cuda)
    if key not in _ASR_INSTANCES:
        _ASR_INSTANCES[key] = SpeechTranscriber(
            model_id=model_id,
            allow_zerogpu_cuda=allow_zerogpu_cuda,
        )
    return _ASR_INSTANCES[key]
