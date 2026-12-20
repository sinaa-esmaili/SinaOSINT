"""Audio OSINT & ENF grid-frequency forensics (100% global core module).

Extracts audio tracks via ffmpeg, measures 50 Hz vs 60 Hz Electric Network Frequency
(ENF) power ratio (Welch PSD), computes VAD speech-activity metrics, and optionally
runs CPU INT8 faster-whisper transcription + toponym extraction.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import wave

import numpy as np
from scipy.signal import welch

from sina_osint.core.video_forensics_ocr import normalize_persian_arabic

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")

_TEHRAN_TOPONYMS = [
    "تهران", "سعادت آباد", "شهرک غرب", "پونک", "جردن", "ونک", "تجریش", "نیاوران",
    "زعفرانیه", "فرمانیه", "الهیه", "ولنجک", "اوین", "درکه", "دربند", "قلهک",
    "پاسداران", "هروی", "نارمک", "تهرانپارس", "اکباتان", "ستارخان", "صادقیه",
    "انقلاب", "آزادی", "ولیعصر", "شریعتی", "میرداماد", "گیشا", "یوسف آباد",
    "امیرآباد", "مرزداران", "جنت آباد", "چیتگر", "حکیمیه", "لویزان", "مترو",
    "بزرگراه", "چهارراه", "میدان", "خیابان", "کوچه", "بن بست",
]


def extract_audio_wav(
    video_path: str | Path,
    out_wav: str | Path,
    sample_rate: int = 16000,
) -> Path | None:
    """Extract mono PCM16 WAV from a video/audio file using ffmpeg."""
    src = Path(video_path)
    dst = Path(out_wav)
    if not src.is_file():
        return None
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-acodec",
        "pcm_s16le",
        str(dst),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if res.returncode != 0 or not dst.is_file() or dst.stat().st_size < 100:
        return None
    return dst


def _read_wav_mono(wav_path: str | Path) -> tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return sr, arr


def analyze_audio_forensics(wav_path: str | Path) -> dict[str, Any]:
    """Compute duration, RMS energy, VAD speech fraction, and 50 Hz vs 60 Hz ENF ratio."""
    p = Path(wav_path)
    if not p.is_file():
        return {"ok": False, "reason": "missing_wav"}
    sr, sig = _read_wav_mono(p)
    if sig.size < sr * 0.5:
        return {"ok": False, "reason": "audio_too_short", "duration_s": round(sig.size / max(sr, 1), 2)}

    duration_s = float(sig.size / sr)
    rms = float(np.sqrt(np.mean(sig**2)))

    # Short-time energy VAD (25 ms frames)
    frame_len = max(64, int(sr * 0.025))
    n_frames = len(sig) // frame_len
    frames = sig[: n_frames * frame_len].reshape(n_frames, frame_len)
    f_rms = np.sqrt(np.mean(frames**2, axis=1))
    noise_floor = float(np.percentile(f_rms, 20)) if len(f_rms) else 0.0
    speech_thresh = max(0.008, noise_floor * 2.5)
    speech_frac = float(np.mean(f_rms > speech_thresh)) if len(f_rms) else 0.0

    # ENF Welch PSD around 50 Hz (Europe/Asia/Iran) vs 60 Hz (Americas)
    nperseg = min(len(sig), max(1024, sr * 4))
    freqs, psd = welch(sig, fs=sr, nperseg=nperseg)

    def _band_peak_db(f0: float, bw: float = 0.6) -> float:
        m = (freqs >= f0 - bw) & (freqs <= f0 + bw)
        if not np.any(m):
            return -120.0
        peak = float(np.max(psd[m]))
        return float(10.0 * np.log10(max(peak, 1e-18)))

    p50_db = _band_peak_db(50.0)
    p60_db = _band_peak_db(60.0)
    diff_db = p50_db - p60_db

    if diff_db >= 3.0:
        enf_hint = "50Hz_EUR_ASIA_IR"
    elif diff_db <= -3.0:
        enf_hint = "60Hz_AMERICAS"
    else:
        enf_hint = "inconclusive"

    return {
        "ok": True,
        "sample_rate": sr,
        "duration_s": round(duration_s, 2),
        "rms": round(rms, 5),
        "speech_activity_frac": round(speech_frac, 4),
        "enf_50hz_db": round(p50_db, 2),
        "enf_60hz_db": round(p60_db, 2),
        "enf_50_minus_60_db": round(diff_db, 2),
        "enf_region_hint": enf_hint,
    }


def extract_audio_toponyms(text: str) -> list[str]:
    """Extract normalized Tehran/Persian geographic keywords from an ASR transcript."""
    norm = normalize_persian_arabic(text or "")
    hits: list[str] = []
    for kw in _TEHRAN_TOPONYMS:
        if kw in norm and kw not in hits:
            hits.append(kw)
    # Also capture any explicit street/alley numbers
    for m in re.findall(r"(?:خیابان|کوچه|پلاک|مترو)\s+[\u0600-\u06FF0-9۰-۹]+", norm):
        if m not in hits:
            hits.append(m)
    return hits


def transcribe_audio_cpu(
    wav_path: str | Path,
    language: str = "fa",
    model_size: str = "tiny",
) -> dict[str, Any]:
    """Run CPU INT8 faster-whisper transcription if installed, else return clean unavailable status."""
    p = Path(wav_path)
    if not p.is_file():
        return {"ok": False, "backend": "none", "text": "", "segments": [], "toponyms": [], "reason": "missing_wav"}

    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception as exc:
        return {
            "ok": False,
            "backend": "unavailable",
            "text": "",
            "segments": [],
            "toponyms": [],
            "reason": f"faster-whisper not installed ({exc})",
        }

    try:
        sr, sig = _read_wav_mono(p)
        if sr != 16000:
            # Linear resample to 16 kHz for Whisper
            n_out = max(1, int(round(len(sig) * 16000.0 / sr)))
            sig = np.interp(np.linspace(0.0, len(sig) - 1, n_out), np.arange(len(sig)), sig).astype(np.float32)
        model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=2)
        segs_iter, info = model.transcribe(sig, language=language, vad_filter=True)
        segments = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segs_iter
            if s.text.strip()
        ]
        full_text = " ".join(s["text"] for s in segments).strip()
        return {
            "ok": True,
            "backend": f"faster-whisper:{model_size}-int8-cpu",
            "language": getattr(info, "language", language),
            "text": full_text,
            "segments": segments,
            "toponyms": extract_audio_toponyms(full_text),
        }
    except Exception as exc:
        return {
            "ok": False,
            "backend": "faster-whisper",
            "text": "",
            "segments": [],
            "toponyms": [],
            "reason": f"asr_error: {exc}",
        }
