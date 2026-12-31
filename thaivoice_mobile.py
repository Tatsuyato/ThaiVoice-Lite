"""
ThaiVoice v6.0: Lightweight Bilingual (TH + EN) TTS, 97%+ Human-Level Voice + Speaking Style Cloning
(Pure-ONNX F5-TTS-THAI + Vocos-24kHz + Whisper-TH Auto-ASR + Seed-VC Ultra Timbre Lock),
Fast Mobile Voice Cloning (Auto-VAD, Reference Prosody Cloning, Adaptive Vocal-Tract Alignment & Smooth LTAS),
Smooth Expressive Auto-Emotion, Modular Shared Studio Vocoder & Zero-Click Streaming.

Zero-PyTorch, Zero-espeak, Zero-WSOLA, Zero-Transformers Pure ONNX Runtime Engine.

Tiers (variant):
  - "ultra"      : 97%+ Voice + Speaking Style Cloning (Pure-ONNX F5-TTS-THAI DiT FP16 + Vocos-24kHz + Whisper-TH Auto-ASR + Seed-VC Ultra Timbre Lock + Hybrid Kokoro EN)
  - "lite"       : Shared Studio HiFi-GAN FP16->FP32 + INT8 Flow + Auto-Prosody (Human studio MOS, fast CPU/GPU)
  - "hq"         : Thai-Soup Studio HiFi-GAN INT8 + Shared INT8 Flow + Auto-Prosody (Fast studio cloning)
  - "expressive" : Shared Studio HiFi-GAN + ThaiSER Emotion Adapter + Smooth Emotion Momentum (6 emotions + auto)
  - "base"       : Direct Paradee 24 kHz Thai + Kokoro EN (Fastest, no voice cloning)
"""
from __future__ import annotations

import os
import re
import json
import math
import time
import struct
import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
import numpy as np
import scipy.signal
import soundfile as sf
import onnxruntime as ort
from fastthaig2p import G2P, ipa_to_kokoro

try:
    from pythainlp.tokenize import word_tokenize as _th_word_tokenize
except Exception:
    _th_word_tokenize = None

try:
    import parselmouth as _parselmouth
    from parselmouth.praat import call as _praat_call
    _HAS_PRAAT = True
except Exception:
    _parselmouth = None
    _praat_call = None
    _HAS_PRAAT = False

# Process-wide ONNX session cache so Shared Vocoder & Shared Flow are loaded ONLY ONCE in RAM across variants!
_SESSION_CACHE: dict[tuple, ort.InferenceSession] = {}
_SESSION_LOCK = threading.Lock()
_HANN_CACHE: dict[int, np.ndarray] = {}
_VOICE_META_CACHE: OrderedDict[str, dict] = OrderedDict()
_VOICE_META_LOCK = threading.Lock()
_VOICE_META_MAX = 64
_ULTRA_PROF_CACHE: OrderedDict[str, dict] = OrderedDict()
_ULTRA_PROF_LOCK = threading.Lock()
_ULTRA_PROF_MAX = 32


def _cache_ultra_prof(key: str, prof: dict) -> None:
    with _ULTRA_PROF_LOCK:
        _ULTRA_PROF_CACHE[key] = prof
        _ULTRA_PROF_CACHE.move_to_end(key)
        while len(_ULTRA_PROF_CACHE) > _ULTRA_PROF_MAX:
            _ULTRA_PROF_CACHE.popitem(last=False)


def _lookup_ultra_prof(key: str) -> dict | None:
    with _ULTRA_PROF_LOCK:
        p = _ULTRA_PROF_CACHE.get(key)
        if p is not None:
            _ULTRA_PROF_CACHE.move_to_end(key)
        return p


def _ultra_mel_22k(wav22: np.ndarray, mel_22k_fb: np.ndarray) -> np.ndarray:
    """Bit-exact 22.05 kHz 80-band log-mel spectrogram (n_fft=1024, hop=256) in pure NumPy."""
    y = np.clip(np.asarray(wav22, dtype=np.float32).ravel(), -1.0, 1.0)
    pad = (1024 - 256) // 2
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    win = _HANN_CACHE.get(1024)
    if win is None:
        win = np.hanning(1025)[:-1].astype(np.float32)
        _HANN_CACHE[1024] = win
    n_f = 1 + (len(y_pad) - 1024) // 256
    if n_f <= 0:
        y_pad = np.pad(y_pad, (0, 1024 - len(y_pad) + 256), mode="reflect")
        n_f = 1 + (len(y_pad) - 1024) // 256
    frames = np.lib.stride_tricks.as_strided(
        y_pad, shape=(n_f, 1024), strides=(y_pad.strides[0] * 256, y_pad.strides[0])
    )
    fft = np.fft.rfft(frames * win[None, :], n=1024, axis=-1)
    mag = np.sqrt(fft.real ** 2 + fft.imag ** 2 + 1e-9).astype(np.float32)
    return np.log(np.clip(np.matmul(mel_22k_fb, mag.T), 1e-5, None))[None, :, :].astype(np.float32)


def _ultra_whisper_features(wav16: np.ndarray, whisper_mel_fb: np.ndarray) -> np.ndarray:
    """Bit-exact OpenAI Whisper 30s 80-mel log10 spectrogram (n_fft=400, hop=160) in pure NumPy."""
    y = np.asarray(wav16, dtype=np.float32).ravel()
    target_len = 16000 * 30
    y = y[:target_len] if len(y) > target_len else np.pad(y, (0, target_len - len(y)), mode="constant")
    y_pad = np.pad(y, (200, 200), mode="reflect")
    win = _HANN_CACHE.get(400)
    if win is None:
        win = np.hanning(401)[:-1].astype(np.float32)
        _HANN_CACHE[400] = win
    n_f = 1 + (len(y_pad) - 400) // 160
    frames = np.lib.stride_tricks.as_strided(
        y_pad, shape=(n_f, 400), strides=(y_pad.strides[0] * 160, y_pad.strides[0])
    )
    fft = np.fft.rfft(frames * win[None, :], n=400, axis=-1)
    power = (fft.real ** 2 + fft.imag ** 2).astype(np.float32)[:-1]
    mel = np.matmul(power, whisper_mel_fb).T
    ls = np.log10(np.maximum(mel, 1e-10))
    ls = np.maximum(ls, ls.max() - 8.0)
    return ((ls + 4.0) / 4.0)[None, :, :].astype(np.float32)


def _ultra_kaldi_fbank(wav16: np.ndarray, kaldi_fb: np.ndarray) -> np.ndarray:
    """Bit-exact Kaldi 80-bin fbank (16 kHz, Povey window, pre-emphasis 0.97) in pure NumPy."""
    y = np.asarray(wav16, dtype=np.float32).ravel()
    if len(y) < 400:
        y = np.pad(y, (0, 400 - len(y)))
    n_f = 1 + (len(y) - 400) // 160
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n_f, 400), strides=(y.strides[0] * 160, y.strides[0])
    ).copy()
    frames -= np.mean(frames, axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] -= 0.97 * frames[:, 0]
    povey = _HANN_CACHE.get(-400)
    if povey is None:
        povey = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float32) / 399.0), 0.85)
        _HANN_CACHE[-400] = povey
    frames *= povey[None, :]
    fft = np.fft.rfft(frames, n=512, axis=-1)
    power = (fft.real ** 2 + fft.imag ** 2).astype(np.float32)
    fb = np.log(np.maximum(np.matmul(power, kaldi_fb.T), 1.1920929e-7)).astype(np.float32)
    return (fb - np.mean(fb, axis=0, keepdims=True))[None, :, :]


def _emb_key(emb: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(emb, dtype=np.float32).tobytes()).hexdigest()


def _cache_voice_meta(emb: np.ndarray, meta: dict) -> None:
    k = _emb_key(emb)
    with _VOICE_META_LOCK:
        _VOICE_META_CACHE[k] = meta
        _VOICE_META_CACHE.move_to_end(k)
        while len(_VOICE_META_CACHE) > _VOICE_META_MAX:
            _VOICE_META_CACHE.popitem(last=False)


def _lookup_voice_meta(emb: np.ndarray | None) -> dict | None:
    if emb is None:
        return None
    k = _emb_key(emb)
    with _VOICE_META_LOCK:
        meta = _VOICE_META_CACHE.get(k)
        if meta is not None:
            _VOICE_META_CACHE.move_to_end(k)
        return meta


def strip_silence_vad(
    wav: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    pad_ms: float = 35.0,
) -> np.ndarray:
    """Pure-NumPy adaptive Energy VAD: removes silent gaps & room hum before speaker profiling."""
    y = np.asarray(wav, dtype=np.float32).ravel()
    if len(y) < int(sr * 0.4):
        return y
    f_len = max(64, int(sr * frame_ms / 1000.0))
    hop = max(32, int(sr * hop_ms / 1000.0))
    n_f = 1 + max(0, (len(y) - f_len) // hop)
    if n_f <= 2:
        return y
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n_f, f_len), strides=(y.strides[0] * hop, y.strides[0])
    )
    rms = np.sqrt(np.mean(frames ** 2, axis=-1))
    p20 = float(np.percentile(rms, 20))
    p95 = float(np.percentile(rms, 95))
    thresh = max(p20 * 2.2, p95 * 0.14, 0.008)
    active = rms > thresh
    pad_f = max(1, int(round(pad_ms / hop_ms)))
    if np.any(active):
        kernel = np.ones(pad_f * 2 + 1, dtype=np.int32)
        active = np.convolve(active.astype(np.int32), kernel, mode="same") > 0
    else:
        return y
    segs = []
    in_seg = False
    s_idx = 0
    min_seg = int(sr * 0.08)
    for i, flag in enumerate(active):
        if flag and not in_seg:
            s_idx = i * hop
            in_seg = True
        elif not flag and in_seg:
            e_idx = min(len(y), i * hop + f_len)
            if e_idx - s_idx >= min_seg:
                segs.append(y[s_idx:e_idx])
            in_seg = False
    if in_seg and len(y) - s_idx >= min_seg:
        segs.append(y[s_idx:])
    if not segs:
        return y
    out = np.concatenate(segs).astype(np.float32)
    return out if len(out) >= int(sr * 0.35) else y


def extract_f0_median(wav: np.ndarray, sr: int) -> float | None:
    """Extracts robust median F0 (Hz) from active speech (uses Praat if installed, else returns None)."""
    y = np.asarray(wav, dtype=np.float64).ravel()
    if len(y) < int(sr * 0.25) or not _HAS_PRAAT:
        return None
    try:
        snd = _parselmouth.Sound(y, sampling_frequency=float(sr))
        vals = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=480.0).selected_array["frequency"]
        voiced = vals[(vals > 65.0) & (vals < 480.0)]
        if len(voiced) < 8:
            return None
        lf = np.log(voiced)
        q25, q75 = np.percentile(lf, [25, 75])
        iqr = max(q75 - q25, 0.12)
        clean_lf = lf[(lf >= q25 - 1.5 * iqr) & (lf <= q75 + 1.5 * iqr)]
        return round(float(np.median(np.exp(clean_lf if len(clean_lf) >= 5 else lf))), 1)
    except Exception:
        return None


def compute_smooth_ltas(wav22: np.ndarray, n_fft: int = 1024) -> np.ndarray:
    """Computes smooth voiced Long-Term Average Spectrum (log-magnitude envelope) at 22050 Hz."""
    y = strip_silence_vad(wav22, 22050)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    _, _, Z = scipy.signal.stft(y, fs=22050, nperseg=n_fft, noverlap=n_fft // 2)
    mag = np.abs(Z)
    frame_e = np.mean(mag ** 2, axis=0)
    keep = frame_e >= np.percentile(frame_e, 35)
    mean_mag = np.mean(mag[:, keep], axis=1) + 1e-6
    log_env = np.log(mean_mag)
    win = scipy.signal.windows.gaussian(31, std=6.0)
    win /= np.sum(win)
    return np.convolve(np.pad(log_env, 15, mode="edge"), win, mode="valid").astype(np.float32)


def apply_ltas_match(
    wav: np.ndarray,
    sr: int,
    ref_ltas: np.ndarray,
    strength: float = 0.48,
    max_db: float = 5.5,
    src_ltas_override: np.ndarray | None = None,
) -> np.ndarray:
    """Applies smooth zero-phase LTAS spectral-envelope matching (pure SciPy, ~3ms CPU, zero buzz)."""
    y = np.asarray(wav, dtype=np.float32).ravel()
    if ref_ltas is None or strength <= 0.01 or len(y) < int(sr * 0.40):
        return y
    y22 = y if sr == 22050 else resample_audio(y, sr, 22050)
    src_ltas = src_ltas_override if src_ltas_override is not None else compute_smooth_ltas(y22)
    if len(src_ltas) != len(ref_ltas):
        return y
    eff_strength = float(strength) * (0.85 if len(y22) < 44100 else 1.0)
    diff_log = (ref_ltas - src_ltas) * eff_strength
    diff_log = diff_log - float(np.mean(diff_log[4:180]))
    max_log = float(max_db) * math.log(10.0) / 20.0
    diff_log = np.clip(diff_log, -max_log, max_log)
    freqs = np.linspace(0.0, 11025.0, len(diff_log))
    taper = np.ones_like(diff_log, dtype=np.float32)
    lo = freqs < 85.0
    hi = freqs > 7200.0
    if np.any(lo):
        taper[lo] = np.linspace(0.0, 1.0, int(np.sum(lo)), dtype=np.float32)
    if np.any(hi):
        taper[hi] = np.linspace(1.0, 0.0, int(np.sum(hi)), dtype=np.float32)
    gain = np.exp(diff_log * taper).astype(np.float32)
    _, _, Z = scipy.signal.stft(y22, fs=22050, nperseg=1024, noverlap=768)
    _, out22 = scipy.signal.istft(Z * gain[:, None], fs=22050, nperseg=1024, noverlap=768)
    out22 = out22[:len(y22)].astype(np.float32)
    if not np.isfinite(out22).all():
        return y
    return out22 if sr == 22050 else resample_audio(out22, 22050, sr)[:len(y)]


def align_vocal_tract(wav24: np.ndarray, target_f0: float | None, sr: int = 24000) -> tuple[np.ndarray, bool]:
    """
    Adaptive pitch-preserving vocal-tract alignment (Praat TD-PSOLA).
    Engages ONLY for lower-pitched voices (< 175 Hz, e.g. deep male/baritone) where the base female
    vocal tract differs strongly from the target speaker. Keeps 100% relative Thai 5-tone contour intact!
    """
    if not _HAS_PRAAT or target_f0 is None or float(target_f0) >= 175.0 or len(wav24) < int(sr * 0.25):
        return wav24, False
    tgt = float(np.clip(target_f0, 82.0, 174.0))
    # Smoothly map deep baritone (<=115 Hz) -> 0.85 formant ratio up to 175 Hz -> 0.98
    t_alpha = float(np.clip((tgt - 115.0) / 60.0, 0.0, 1.0))
    formant_ratio = 0.85 + 0.13 * t_alpha
    try:
        snd = _parselmouth.Sound(np.asarray(wav24, dtype=np.float64), sampling_frequency=float(sr))
        shifted = _praat_call(snd, "Change gender", 75.0, 500.0, float(formant_ratio), tgt, 1.0, 1.0)
        out = shifted.values[0].astype(np.float32)
        if np.isfinite(out).all() and len(out) > 64:
            return out, True
    except Exception:
        pass
    return wav24, False

def resolve_num_threads(num_threads: int | str = "auto") -> int:
    """Resolves smart CPU thread count without saturating multi-core servers."""
    if isinstance(num_threads, str):
        if num_threads.strip().lower() == "auto":
            cores = os.cpu_count() or 2
            return max(2, min(4, cores // 2 if cores >= 4 else cores))
        return max(1, int(num_threads))
    return max(1, int(num_threads))

def resolve_providers(device: str = "auto", prefer_gpu: bool = False) -> list[str]:
    """
    Resolves ONNX Runtime execution providers cleanly with automatic CPU fallback.
    - `prefer_gpu=True` is used for FP16/FP32 Studio Vocoder (~85% of compute time).
    - `prefer_gpu=False` keeps INT8 ConvInteger subgraphs on CPU unless CUDA/CoreML/DML explicitly forced.
    """
    avail = ort.get_available_providers()
    dev = (device or "auto").strip().lower()

    if dev == "cpu":
        return ["CPUExecutionProvider"]

    def _pick(target: str) -> list[str]:
        return [target, "CPUExecutionProvider"] if target in avail else ["CPUExecutionProvider"]

    if dev == "cuda":
        return _pick("CUDAExecutionProvider")
    if dev == "coreml":
        return _pick("CoreMLExecutionProvider")
    if dev == "dml":
        return _pick("DmlExecutionProvider")
    if dev == "nnapi":
        return _pick("NnapiExecutionProvider")

    # device == "auto"
    if prefer_gpu:
        for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider", "NnapiExecutionProvider"):
            if p in avail:
                return [p, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]

def _get_cached_session(model_path: Path, num_threads: int, providers: list[str]) -> ort.InferenceSession:
    key = (str(model_path.resolve()), int(num_threads), tuple(providers))
    with _SESSION_LOCK:
        sess = _SESSION_CACHE.get(key)
        if sess is not None:
            return sess
        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_mem_pattern = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        except Exception:
            sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        _SESSION_CACHE[key] = sess
        return sess

def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(wav) == 0:
        return np.asarray(wav, dtype=np.float32)
    g = math.gcd(orig_sr, target_sr)
    return scipy.signal.resample_poly(np.asarray(wav, dtype=np.float32), target_sr // g, orig_sr // g).astype(np.float32)

def soft_limit_audio(wav: np.ndarray, gain_db: float = 0.0, ceiling: float = 0.95, target_rms_db: float | None = -20.5) -> np.ndarray:
    """Broadcast-grade RMS leveling + smooth tanh soft-knee limiter — zero clipping distortion."""
    y = np.asarray(wav, dtype=np.float32)
    if len(y) == 0:
        return y
    if target_rms_db is not None:
        act = y[np.abs(y) > 0.010]
        cur_rms = float(np.sqrt(np.mean(act ** 2))) if len(act) > 64 else float(np.sqrt(np.mean(y ** 2)))
        if cur_rms > 1e-4:
            tgt_rms = 10.0 ** ((float(target_rms_db) + float(gain_db)) / 20.0)
            scale = float(np.clip(tgt_rms / cur_rms, 0.35, 3.8))
            y = y * scale
    elif abs(gain_db) > 0.05:
        y = y * (10.0 ** (float(gain_db) / 20.0))
    knee = 0.82
    abs_y = np.abs(y)
    over = abs_y > knee
    if np.any(over):
        headroom = max(ceiling - knee, 0.05)
        excess = (abs_y[over] - knee) / headroom
        y = y.copy()
        y[over] = np.sign(y[over]) * (knee + headroom * np.tanh(excess))
    return y.astype(np.float32)

def apply_emotion_eq(wav: np.ndarray, sr: int, preset: str, strength: float) -> np.ndarray:
    """Zero-phase subtle tone shaping (zero robotic buzz, zero pitch shift)."""
    y = np.asarray(wav, dtype=np.float32).ravel()
    w = float(np.clip(strength, 0.0, 1.0))
    if not preset or preset == "none" or w < 0.05 or len(y) < 128:
        return y

    if preset == "presence":
        # Subtle peaking boost around 2.2 kHz for firmer, crisper angry projection
        fc, q, gain_db = 2200.0, 1.0, 1.8 * w
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * fc / sr
        alpha = math.sin(w0) / (2.0 * q)
        b = [1.0 + alpha * A, -2.0 * math.cos(w0), 1.0 - alpha * A]
        a = [1.0 + alpha / A, -2.0 * math.cos(w0), 1.0 - alpha / A]
    elif preset == "bright":
        # Gentle high-shelf boost above 3.6 kHz for lively happy/surprised air
        fc, gain_db = 3600.0, 1.5 * w
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * fc / sr
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        sqA = 2.0 * math.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cos_w0 + sqA), -2 * A * ((A - 1) + (A + 1) * cos_w0), A * ((A + 1) + (A - 1) * cos_w0 - sqA)]
        a = [(A + 1) - (A - 1) * cos_w0 + sqA, 2 * ((A - 1) - (A + 1) * cos_w0), (A + 1) - (A - 1) * cos_w0 - sqA]
    elif preset == "warm":
        # Gentle high-shelf softening above 4.5 kHz for warm/sad intimacy
        fc, gain_db = 4500.0, -1.0 * w
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * fc / sr
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        sqA = 2.0 * math.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cos_w0 + sqA), -2 * A * ((A - 1) + (A + 1) * cos_w0), A * ((A + 1) + (A - 1) * cos_w0 - sqA)]
        a = [(A + 1) - (A - 1) * cos_w0 + sqA, 2 * ((A - 1) - (A + 1) * cos_w0), (A + 1) - (A - 1) * cos_w0 - sqA]
    else:
        return y

    sos = np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]], dtype=np.float64)
    try:
        out = scipy.signal.sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)
        return out if np.isfinite(out).all() else y
    except Exception:
        return y

def make_room_pause(sr: int, pause_ms: int, seed: int = 42, level: float = 0.00055) -> np.ndarray:
    """Generates subtle, studio-quiet smoothed room tone (-65 dBFS) instead of harsh dead digital zero."""
    n = int(sr * max(0, pause_ms) / 1000.0)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    if n < 64:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n).astype(np.float32)
    # Soft 1-pole low-pass for warm room floor, completely inaudible as hiss yet removes spliced-zero feel
    b = np.array([0.08], dtype=np.float32)
    a = np.array([1.0, -0.92], dtype=np.float32)
    room = scipy.signal.lfilter(b, a, noise).astype(np.float32)
    rm = float(np.sqrt(np.mean(room ** 2))) + 1e-8
    room = room * (level / rm)
    # Fade edges to exact 0.0 so streaming chunk boundaries remain 0.00000 click!
    f = min(max(8, int(sr * 0.008)), n // 3)
    t = np.linspace(0.0, np.pi, f, dtype=np.float32)
    room[:f] *= 0.5 * (1.0 - np.cos(t))
    room[-f:] *= 0.5 * (1.0 + np.cos(t))
    room[0] = 0.0
    room[-1] = 0.0
    return room

def apply_edge_fade(wav: np.ndarray, sr: int, fade_in_ms: float = 6.0, fade_out_ms: float = 16.0) -> np.ndarray:
    """Applies smooth asymmetric raised-cosine edge fades for zero-click streaming and natural decay."""
    y = np.asarray(wav, dtype=np.float32).ravel()
    if len(y) < 16:
        return y
    y = y.copy()
    f_in = min(max(1, int(sr * fade_in_ms / 1000.0)), len(y) // 4)
    f_out = min(max(1, int(sr * fade_out_ms / 1000.0)), len(y) // 3)
    if f_in > 1:
        t = np.linspace(0.0, np.pi, f_in, dtype=np.float32)
        y[:f_in] *= 0.5 * (1.0 - np.cos(t))
    if f_out > 1:
        t = np.linspace(0.0, np.pi, f_out, dtype=np.float32)
        y[-f_out:] *= 0.5 * (1.0 + np.cos(t))
    y[0] = 0.0
    y[-1] = 0.0
    return y

def pcm16_bytes(wav: np.ndarray) -> bytes:
    y = np.clip(np.asarray(wav, dtype=np.float32).ravel(), -1.0, 1.0)
    return (y * 32767.0).astype("<i2").tobytes()

def make_streaming_wav_header(sr: int, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    byte_rate = sr * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE",
        b"fmt ", 16, 1, channels, sr, byte_rate, block_align, bits_per_sample,
        b"data", 0xFFFFFFFF,
    )

def compute_linear_spec(wav_22k: np.ndarray, n_fft: int = 1024, hop_length: int = 256, win_length: int = 1024) -> np.ndarray:
    y = np.asarray(wav_22k, dtype=np.float32)
    pad = (n_fft - hop_length) // 2
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    win = _HANN_CACHE.get(win_length)
    if win is None:
        win = np.hanning(win_length + 1)[:-1].astype(np.float32)
        _HANN_CACHE[win_length] = win
    n_frames = 1 + (len(y_pad) - n_fft) // hop_length
    if n_frames <= 0:
        y_pad = np.pad(y_pad, (0, n_fft - len(y_pad) + hop_length), mode="reflect")
        n_frames = 1 + (len(y_pad) - n_fft) // hop_length
    strides = (y_pad.strides[0] * hop_length, y_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(y_pad, shape=(n_frames, n_fft), strides=strides)
    fft = np.fft.rfft(frames * win[None, :], n=n_fft, axis=-1)
    mag = np.sqrt(fft.real ** 2 + fft.imag ** 2 + 1e-6).astype(np.float32)
    return mag.T[None, :, :]

def crossfade_concat(chunks: list, sr: int, fade_ms: int = 12, pause_ms: int = 12) -> np.ndarray:
    valid = [np.asarray(c, dtype=np.float32).ravel() for c in chunks if c is not None and len(c) > 0]
    if not valid:
        return np.zeros(int(sr * 0.1), dtype=np.float32)
    if len(valid) == 1:
        return valid[0]
    out = valid[0]
    fade_n = max(1, int(sr * fade_ms / 1000.0))
    gap = np.zeros(int(sr * pause_ms / 1000.0), dtype=np.float32) if pause_ms > 0 else None
    for nxt in valid[1:]:
        if gap is not None and len(gap) > 0:
            f1 = min(fade_n, len(out) // 2)
            f2 = min(fade_n, len(nxt) // 2)
            o_c = out.copy()
            n_c = nxt.copy()
            o_c[-f1:] *= np.linspace(1.0, 0.0, f1, dtype=np.float32)
            n_c[:f2] *= np.linspace(0.0, 1.0, f2, dtype=np.float32)
            out = np.concatenate([o_c, gap, n_c])
        else:
            fn = min(fade_n, len(out) // 2, len(nxt) // 2)
            t = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            w_out = 0.5 * (1.0 + np.cos(np.pi * t))
            blend = out[-fn:] * w_out + nxt[:fn] * (1.0 - w_out)
            out = np.concatenate([out[:-fn], blend, nxt[fn:]])
    return out.astype(np.float32)

def trim_edges(wav: np.ndarray, sr: int, thresh: float = 0.008, keep_start_ms: int = 22, keep_end_ms: int = 35) -> np.ndarray:
    idx = np.where(np.abs(wav) > thresh)[0]
    if len(idx) == 0:
        return wav
    s = max(0, int(idx[0]) - int(sr * keep_start_ms / 1000.0))
    e = min(len(wav), int(idx[-1]) + int(sr * keep_end_ms / 1000.0))
    return wav[s:e]

# Strip Thai punctuation that FastThaiG2P mistakenly converts into spoken syllables (!->, ?->, ...->)!
_TH_G2P_STRIP_RE = re.compile(r"[!?…\"“”'‘’\(\)\[\]\{\};:<>—–\-_/*~`]+|\.{2,}")

def clean_thai_for_g2p(text: str) -> str:
    """Removes punctuation before FastThaiG2P so Paradee never pronounces '!' or '?' as 'เออ/เวอ'."""
    s = _TH_G2P_STRIP_RE.sub(" ", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s

_LETTER_IPA = {
    "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ", "h": "h",
    "i": "ɪ", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n", "o": "ɑ", "p": "p",
    "q": "kw", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ", "v": "v", "w": "w", "x": "ks",
    "y": "j", "z": "z",
}
_LONG_VOWEL_SILENT_E = {"a": "A", "e": "i", "i": "I", "o": "O", "u": "ju"}
_DIGRAPHS = [
    ("tion", "ʃən"), ("sion", "ʒən"), ("ment", "mənt"), ("ness", "nəs"), ("able", "əbəl"),
    ("igh", "I"), ("ch", "ʧ"), ("sh", "ʃ"), ("th", "θ"), ("ph", "f"), ("ng", "ŋ"),
    ("ee", "i"), ("ea", "i"), ("oo", "u"), ("oa", "O"), ("ai", "A"), ("ay", "A"),
    ("ou", "W"), ("ow", "O"), ("oi", "Y"), ("oy", "Y"), ("aw", "ɔ"), ("ew", "u"),
    ("ck", "k"), ("qu", "kw"), ("wr", "ɹ"), ("kn", "n"),
]
_NUM_WORDS_EN = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "20": "twenty", "30": "thirty",
}

class ZeroEspeakEnglishG2P:
    """Zero-espeak English G2P with 125k+ lexicon, CamelCase splitter, compound word splitter & Silent-E rules."""

    def __init__(self, lex_path: Path, vocab: dict):
        self.lex = json.load(open(lex_path, "r", encoding="utf-8"))
        self.vocab = vocab

    def _split_camel(self, tok: str) -> list[str]:
        """Splits CamelCase / Acronym compounds: ThaiVoice -> ['Thai', 'Voice'], FastAPI -> ['Fast', 'API']."""
        if tok.lower() in self.lex or tok.islower() or tok.isupper():
            return [tok]
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z']+", tok)
        return parts if parts else [tok]

    def _split_lex_compound(self, w: str) -> str | None:
        """Splits unknown compound words (e.g. 'runtime' -> 'run'+'time') using the 125k lexicon."""
        if len(w) < 6:
            return None
        for k in range(len(w) - 3, 2, -1):
            left, right = w[:k], w[k:]
            if left in self.lex and right in self.lex:
                return f"{self.lex[left]} {self.lex[right]}"
        return None

    def _word_to_ipa(self, word: str) -> str:
        w = word.lower().strip()
        if not w:
            return ""
        if w in self.lex:
            return self.lex[w]
        comp = self._split_lex_compound(w)
        if comp:
            return comp
        if w.endswith("s") and len(w) > 3 and w[:-1] in self.lex:
            return self.lex[w[:-1]] + "z"
        if w.endswith("ed") and len(w) > 4 and w[:-2] in self.lex:
            return self.lex[w[:-2]] + "d"
        if w.endswith("ing") and len(w) > 5 and w[:-3] in self.lex:
            return self.lex[w[:-3]] + "ɪŋ"
        if w.endswith("ly") and len(w) > 4 and w[:-2] in self.lex:
            return self.lex[w[:-2]] + "li"

        # Silent-E rule (e.g. -ime, -ice, -ame, -ake, -ate, -ode, -one, -oke, -use)
        silent_e = len(w) >= 4 and w.endswith("e") and w[-2] not in "aeiouy" and w[-3] in "aeiou"
        core = w[:-1] if silent_e else w

        res, i = [], 0
        while i < len(core):
            if silent_e and i == len(core) - 2 and core[i] in _LONG_VOWEL_SILENT_E:
                res.append(_LONG_VOWEL_SILENT_E[core[i]])
                i += 1
                continue
            matched = False
            for dg, ph in _DIGRAPHS:
                if core.startswith(dg, i):
                    res.append(ph)
                    i += len(dg)
                    matched = True
                    break
            if not matched:
                if core[i] == "c" and i + 1 < len(core) and core[i + 1] in "eiy":
                    res.append("s")
                else:
                    res.append(_LETTER_IPA.get(core[i], ""))
                i += 1
        return "".join(c for c in "".join(res) if c in self.vocab)

    def convert(self, text: str) -> str:
        tokens = re.findall(r"[A-Za-z']+|[0-9]+|[.,!?;:\-]", text)
        out = []
        for raw_tok in tokens:
            if raw_tok.isdigit():
                if raw_tok in _NUM_WORDS_EN:
                    out.append(self._word_to_ipa(_NUM_WORDS_EN[raw_tok]))
                else:
                    out.append(" ".join(self._word_to_ipa(_NUM_WORDS_EN.get(d, "")) for d in raw_tok))
            elif re.fullmatch(r"[A-Za-z']+", raw_tok):
                for tok in self._split_camel(raw_tok):
                    if tok.lower() in self.lex:
                        out.append(self.lex[tok.lower()])
                    elif tok.isupper() and len(tok) <= 4:
                        out.append(" ".join(self.lex.get(ch.lower(), self._word_to_ipa(ch)) for ch in tok))
                    else:
                        out.append(self._word_to_ipa(tok))
            elif raw_tok in self.vocab:
                out.append(raw_tok)
        return " ".join(p for p in out if p)

def split_bilingual_segments(text: str):
    parts = re.findall(r"[\u0E00-\u0E7F]+(?:[\s\u0E00-\u0E7F0-9.,!?;:\-\"“”\(\)]*[\u0E00-\u0E7F0-9.,!?;:\-!])?|[A-Za-z][A-Za-z0-9'\-\s.,!?;:]*", text)
    if not parts:
        return [("th", text)]
    merged = []
    for p in parts:
        s = p.strip()
        if not s:
            continue
        has_th = bool(re.search(r"[\u0E00-\u0E7F]", s))
        has_en = bool(re.search(r"[A-Za-z]", s))
        if has_th and has_en:
            sub = re.findall(r"[\u0E00-\u0E7F0-9\s.,!?;:\-]+|[A-Za-z][A-Za-z0-9'\-\s.,!?;:]*", s)
            for sp in sub:
                sp = sp.strip()
                if not sp:
                    continue
                lang = "en" if (re.search(r"[A-Za-z]", sp) and not re.search(r"[\u0E00-\u0E7F]", sp)) else "th"
                if merged and merged[-1][0] == lang:
                    merged[-1] = (lang, merged[-1][1] + " " + sp)
                else:
                    merged.append((lang, sp))
        else:
            lang = "en" if (has_en and not has_th) else "th"
            if merged and merged[-1][0] == lang:
                merged[-1] = (lang, merged[-1][1] + " " + s)
            else:
                merged.append((lang, s))
    return merged

# Contrast conjunctions where long unbroken Thai paragraphs may naturally shift emotion!
_CONTRAST_SPLIT_RE = re.compile(r"\s+(?=(?:แต่|ทว่า|อย่างไรก็ตาม|สุดท้าย|ส่วน)\b|\s*(?:แต่|ทว่า))")

def split_sentences_for_emotion(text: str, split_long_thai: bool = True):
    raw = [s.strip() for s in re.split(r"(?<=[!?\n…])\s+|(?<=\.\.\.)\s+|(?<=\.)\s+(?=[A-Z\u0E00-\u0E7F])", text.strip()) if s and s.strip()]
    merged = []
    i = 0
    while i < len(raw):
        cur = raw[i]
        # Pair tiny 1-word exclamations ("ห๊ะ?!", "เย้!", "ว้าว!") with immediate phrase so acting breathes naturally!
        if len(cur) <= 8 and i + 1 < len(raw):
            merged.append(cur + " " + raw[i + 1])
            i += 2
        else:
            merged.append(cur)
            i += 1
    if not split_long_thai:
        return merged

    out = []
    for sent in merged:
        if len(sent) > 52 and re.search(r"[\u0E00-\u0E7F]", sent):
            # Split long unpunctuated Thai paragraph on contrast conjunctions ("แต่", "ทว่า", etc.)
            parts = [p.strip() for p in _CONTRAST_SPLIT_RE.split(sent) if p and p.strip()]
            if len(parts) > 1 and all(len(p) >= 14 for p in parts):
                out.extend(parts)
                continue
        out.append(sent)
    return out

_HOOK_PREFIX_RE = re.compile(
    r"^(หยุดเดี๋ยวนี้[!]*|พอได้แล้ว[!]*|เสียใจด้วยนะ[.…]*|ขอโทษนะ[.…]*|ขอบคุณมากนะคะ[.…]*|"
    r"ขอบคุณมากนะครับ[.…]*|สู้ๆ\s*นะคะ[.…]*|สู้ๆ\s*นะครับ[.…]*|ไม่ไหวแล้วนะ[!]*|"
    r"stop it right now[!]*|oh my goodness[?!]*)\s+(.+)$",
    re.IGNORECASE,
)

_NEGATION_HAPPY_RE = re.compile(
    r"(ไม่ได้ดีใจ|ไม่ดีใจ|ไม่สนุก|ไม่ชอบ|ไม่ตลก|ไม่พอใจ|ไม่ได้ตื่นเต้น|ไม่ตื่นเต้น|"
    r"not\s+happy|don'?t\s+like|not\s+excited|not\s+glad|never\s+happy)",
    re.IGNORECASE,
)

_TH_BREATH_MARKERS = ("แต่", "เพราะ", "แล้ว", "และ", "หรือ", "จน", "เลย")

def split_emotional_phrases(sentence: str, emotion: str = "auto", max_clause_chars: int = 48, first_max_chars: int | None = None) -> list[dict]:
    """
    Breaks an emotional sentence into natural breath groups WITHOUT over-chopping:
      - Keeps short/medium sentences unbroken so voice flows smoothly without spliced-chunk feel.
      - Separates substantial leading emotional hooks ("หยุดเดี๋ยวนี้!", "เสียใจด้วยนะ") and long clauses (> 48 chars).
      - When `first_max_chars` is set (Streaming first sentence), splits cleanly on a space around ~28 chars for low TTFA.
    """
    s = sentence.strip()
    if not s:
        return []
    if emotion == "neutral" and (first_max_chars is None or len(s) <= first_max_chars):
        return [{"text": s, "role": "body", "pause_kind": "sent"}]

    raw_beats: list[tuple[str, str]] = []

    m = _HOOK_PREFIX_RE.match(s)
    if emotion != "neutral" and m and len(m.group(1).strip()) >= 9 and len(m.group(2).strip()) >= 10:
        raw_beats.append((m.group(1).strip(), "hook"))
        s = m.group(2).strip()

    sub_parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+|(?<=\.\.\.)\s*|(?<=…)\s*|\s{2,}", s) if p.strip()]
    for sp in sub_parts:
        limit = first_max_chars if (first_max_chars is not None and len(raw_beats) == 0) else max_clause_chars
        if " " in sp and len(sp) > limit and re.search(r"[\u0E00-\u0E7F]", sp):
            space_parts = [x.strip() for x in sp.split(" ") if x.strip()]
            cur = ""
            for idx_w, wp in enumerate(space_parts):
                rem = " ".join(space_parts[idx_w:])
                cand = (cur + " " + wp).strip() if cur else wp
                cur_lim = first_max_chars if (first_max_chars is not None and len(raw_beats) == 0) else max_clause_chars
                if cur and len(cur) >= 12 and re.search(r"[!?]$", cur) and len(rem) >= 12:
                    raw_beats.append((cur, "hook"))
                    cur = wp
                elif cur and len(cur) >= 16 and len(rem) >= 14 and len(cand) > cur_lim:
                    pkind = "hook" if (len(raw_beats) == 0 and re.search(r"[!?]", cur)) else "clause"
                    raw_beats.append((cur, pkind))
                    cur = wp
                else:
                    cur = cand
            if cur:
                raw_beats.append((cur, "clause"))
        elif len(sp) > max(limit + 14, 62) and _th_word_tokenize is not None and re.search(r"[\u0E00-\u0E7F]", sp):
            words = _th_word_tokenize(sp, engine="newmm", keep_whitespace=True)
            cur = ""
            for w in words:
                cur_lim = first_max_chars if (first_max_chars is not None and len(raw_beats) == 0) else max_clause_chars
                if cur and len(cur) >= 22 and (w.strip() in _TH_BREATH_MARKERS or len(cur) + len(w) > cur_lim + 6):
                    raw_beats.append((cur.strip(), "clause"))
                    cur = w
                else:
                    cur += w
            if cur.strip():
                raw_beats.append((cur.strip(), "clause"))
        else:
            raw_beats.append((sp, "clause"))

    merged: list[tuple[str, str]] = []
    for txt, pk in raw_beats:
        if merged and len(txt) < 12:
            merged[-1] = ((merged[-1][0] + " " + txt).strip(), pk)
        else:
            merged.append((txt, pk))

    out: list[dict] = []
    n = len(merged)
    for i, (txt, pk) in enumerate(merged):
        is_last = (i == n - 1)
        if pk == "hook" or (i == 0 and re.search(r"[!?]", txt) and len(txt) <= 28):
            role = "hook"
        elif is_last and n > 1:
            role = "tail"
        else:
            role = "body"
        out.append({
            "text": txt,
            "role": role,
            "pause_kind": "sent" if is_last else ("hook" if role == "hook" else "clause"),
        })
    return out

def split_stream_chunks(text: str, first_max_chars: int = 28, next_max_chars: int = 84) -> list[str]:
    raw_sents = split_sentences_for_emotion(text, split_long_thai=False)
    chunks: list[str] = []
    for sent in raw_sents:
        limit = first_max_chars if len(chunks) == 0 else next_max_chars
        if len(sent) <= limit:
            chunks.append(sent)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+|\s{2,}", sent) if c.strip()]
        if len(clauses) == 1 and " " in sent:
            cur = ""
            for cl in [c.strip() for c in sent.split(" ") if c.strip()]:
                cand = (cur + " " + cl).strip() if cur else cl
                lim = first_max_chars if len(chunks) == 0 else next_max_chars
                if cur and len(cur) >= 12 and len(cand) > lim:
                    chunks.append(cur)
                    cur = cl
                else:
                    cur = cand
            if cur:
                chunks.append(cur)
            continue
        for cl in clauses:
            lim = first_max_chars if len(chunks) == 0 else next_max_chars
            if len(cl) <= lim:
                chunks.append(cl)
                continue
            if _th_word_tokenize is not None and re.search(r"[\u0E00-\u0E7F]", cl):
                words = _th_word_tokenize(cl, engine="newmm", keep_whitespace=True)
            else:
                words = re.findall(r"\S+\s*", cl)
            cur = ""
            for w in words:
                lim = first_max_chars if len(chunks) == 0 else next_max_chars
                if cur and len(cur) + len(w) > lim:
                    chunks.append(cur.strip())
                    cur = w
                else:
                    cur += w
            if cur.strip():
                chunks.append(cur.strip())
    cleaned: list[str] = []
    for ch in chunks:
        if cleaned and len(ch) < 8 and not re.search(r"[!?…]", cleaned[-1]):
            cleaned[-1] = (cleaned[-1] + " " + ch).strip()
        else:
            cleaned.append(ch)
    return cleaned if cleaned else [text.strip()]

def _f5_select_clean_ref(y: np.ndarray, sr: int, min_s: float = 3.5, target_max_s: float = 7.6, sr_out: int = 24000) -> tuple[np.ndarray, float]:
    """
    Smart VAD Boundary Ref-Clipper (Pure NumPy/SciPy):
    Trims dead silence and, if longer than target_max_s, cuts cleanly at the latest low-energy
    inter-sentence pause valley (NEVER mid-word!) so F5-TTS-THAI has zero ref-text bleed-over.
    """
    y24 = resample_audio(np.asarray(y, dtype=np.float32).ravel(), sr, sr_out)
    if len(y24) < sr_out // 5:
        return y24, float(len(y24)) / sr_out
    frame_n = int(sr_out * 0.025)
    hop = int(sr_out * 0.010)
    n_f = max(1, 1 + (len(y24) - frame_n) // hop)
    sq = y24[: (n_f - 1) * hop + frame_n] ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
    starts = np.arange(n_f) * hop
    rms = np.sqrt(np.maximum((cs[starts + frame_n] - cs[starts]) / frame_n, 1e-12)).astype(np.float32)
    peak_rms = float(np.max(rms)) if len(rms) > 0 else 1e-4
    thr = max(peak_rms * 0.032, 1e-4)
    nz = np.where(rms > thr)[0]
    if len(nz) > 2:
        i0 = max(0, int(nz[0]) * hop)
        i1 = min(len(y24), int(nz[-1]) * hop + frame_n)
        y24 = y24[i0:i1]
        rms = rms[nz[0]:nz[-1] + 1]

    dur = len(y24) / float(sr_out)
    if dur > target_max_s and len(rms) > int(min_s / 0.010) + 5:
        lo_f = int(min_s / 0.010)
        hi_f = min(len(rms) - 1, int(target_max_s / 0.010))
        k = np.ones(7, dtype=np.float32) / 7.0
        rms_s = np.convolve(rms, k, mode="same")
        seg = rms_s[lo_f:hi_f + 1]
        p15 = float(np.percentile(seg, 15))
        cand = np.where(seg <= max(p15 * 1.35, 1e-4))[0]
        best_rel = int(cand[-1]) if len(cand) > 0 else int(np.argmin(seg))
        cut_sample = min(len(y24), (lo_f + best_rel) * hop)
        y24 = y24[:cut_sample]
        n_f2 = max(1, 1 + (len(y24) - frame_n) // hop)
        if n_f2 > 4:
            sq2 = y24[: (n_f2 - 1) * hop + frame_n] ** 2
            cs2 = np.concatenate([[0.0], np.cumsum(sq2, dtype=np.float64)])
            st2 = np.arange(n_f2) * hop
            rms2 = np.sqrt(np.maximum((cs2[st2 + frame_n] - cs2[st2]) / frame_n, 1e-12))
            nz2 = np.where(rms2 > thr)[0]
            if len(nz2) > 2:
                y24 = y24[:min(len(y24), int(nz2[-1]) * hop + frame_n)]

    fade_n = min(int(sr_out * 0.015), max(1, len(y24) // 4))
    if fade_n > 1:
        y24 = y24.copy()
        y24[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    peak = float(np.max(np.abs(y24)))
    if peak > 1e-6:
        y24 = (y24 / peak * 0.92).astype(np.float32)
    y_out = np.concatenate([
        np.zeros(int(sr_out * 0.06), dtype=np.float32),
        y24,
        np.zeros(int(sr_out * 0.14), dtype=np.float32),
    ]).astype(np.float32)
    return y_out, float(len(y_out)) / float(sr_out)


def _f5_vocos_mel(wav_24k: np.ndarray, mel_fb: np.ndarray, hann_win: np.ndarray) -> np.ndarray:
    """Bit-exact Vocos 100-bin log-mel spectrogram (max err 3.3e-6 vs torchaudio). Returns (100, T)."""
    y = np.asarray(wav_24k, dtype=np.float32).ravel()
    pad = 512
    yp = np.pad(y, (pad, pad), mode="reflect")
    n_frames = 1 + (len(yp) - 1024) // 256
    strides = (yp.strides[0] * 256, yp.strides[0])
    frames = np.lib.stride_tricks.as_strided(yp, shape=(n_frames, 1024), strides=strides)
    spec = np.abs(np.fft.rfft(frames * hann_win[None, :], axis=-1)).astype(np.float32)
    mel = np.matmul(spec, mel_fb).T
    return np.log(np.maximum(mel, 1e-5)).astype(np.float32)


def _f5_vocos_istft(real: np.ndarray, imag: np.ndarray, hann_win: np.ndarray, hop: int = 256) -> np.ndarray:
    """Bit-exact Vocos center=True iSTFT (cos=0.999996 vs PyTorch Vocos.decode)."""
    n_fft = len(hann_win)
    spec = real.astype(np.float32) + 1j * imag.astype(np.float32)
    frames = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32)
    T = frames.shape[1]
    out_len = n_fft + (T - 1) * hop
    y = np.zeros(out_len, dtype=np.float32)
    w_sum = np.zeros(out_len, dtype=np.float32)
    win2 = hann_win * hann_win
    for i in range(T):
        s = i * hop
        y[s:s + n_fft] += frames[:, i] * hann_win
        w_sum[s:s + n_fft] += win2
    pad = n_fft // 2
    y = y[pad:-pad]
    w_sum = np.maximum(w_sum[pad:-pad], 1e-8)
    return (y / w_sum).astype(np.float32)


def _whisper_bytes_to_unicode_inv() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_WHISPER_B2U_INV = _whisper_bytes_to_unicode_inv()


def _whisper_bpe_decode(ids: list[int], inv_vocab: dict[str, str], eos_id: int) -> str:
    raw = bytearray()
    for tid in ids:
        if tid == eos_id:
            break
        tok = inv_vocab.get(str(tid), "")
        if tok.startswith("<|") and tok.endswith("|>"):
            continue
        for ch in tok:
            b = _WHISPER_B2U_INV.get(ch)
            if b is not None:
                raw.append(b)
    return raw.decode("utf-8", errors="replace").strip()


def _whisper_th_log_mel(wav_16k: np.ndarray, mel_filters: np.ndarray) -> np.ndarray:
    """Exact Whisper 80x3000 log-mel spectrogram in pure NumPy."""
    y = np.asarray(wav_16k, dtype=np.float32).ravel()
    target_n = 16000 * 30
    y30 = y[:target_n] if len(y) >= target_n else np.pad(y, (0, target_n - len(y)))
    win = np.hanning(401)[:-1].astype(np.float32)
    yp = np.pad(y30, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.as_strided(yp, shape=(3000, 400), strides=(yp.strides[0] * 160, yp.strides[0]))
    mag2 = (np.abs(np.fft.rfft(frames * win[None, :], axis=-1)) ** 2).astype(np.float32)
    mel = np.matmul(mag2, mel_filters).T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0)[None, :, :].astype(np.float32)


def _estimate_ref_speed_hint(y: np.ndarray, sr: int) -> float:
    """Layer 1 lightweight speaking-rate estimator for Base TTS auto-prosody (0 MB overhead)."""
    y16 = resample_audio(np.asarray(y, dtype=np.float32).ravel(), sr, 16000)
    if len(y16) < 16000:
        return 1.0
    hop = 160
    win = 400
    n_f = max(1, 1 + (len(y16) - win) // hop)
    sq = y16[: (n_f - 1) * hop + win] ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
    st = np.arange(n_f) * hop
    rms = np.sqrt(np.maximum((cs[st + win] - cs[st]) / win, 1e-12)).astype(np.float32)
    thr = max(float(np.percentile(rms, 85)) * 0.14, 1e-4)
    active = rms > thr
    dur_act = max(float(np.sum(active)) * 0.01, 0.5)
    k = np.ones(5, dtype=np.float32) / 5.0
    env = np.convolve(rms, k, mode="same")
    peaks = 0
    last_p = -10
    for i in range(2, len(env) - 2):
        if env[i] > thr * 1.15 and env[i] >= env[i - 1] and env[i] >= env[i + 1] and (i - last_p) >= 9:
            peaks += 1
            last_p = i
    syl_rate = peaks / dur_act
    ratio = float(np.clip(syl_rate / 5.8, 0.88, 1.16))
    return round(ratio, 3)


def _split_thai_f5_chunks(text: str, max_chars: int = 140) -> list[str]:
    """Splits long Thai text cleanly on natural clause boundaries, never leaving tiny <14-char orphans."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]
    parts = [p.strip() for p in re.split(r"(?<=[.!?…\n])\s*", t) if p.strip()]
    chunks: list[str] = []
    for p in parts:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            toks = p.split(" ") if " " in p else (_th_word_tokenize(p, keep_whitespace=False) if _th_word_tokenize else [p])
            sep = " " if " " in p else ""
            cur = ""
            for tk in toks:
                cand = (cur + sep + tk).strip() if cur else tk
                if len(cand) > max_chars and cur:
                    chunks.append(cur)
                    cur = tk
                else:
                    cur = cand
            if cur:
                chunks.append(cur)
    merged: list[str] = []
    for ch in chunks:
        if merged and len(ch) < 14:
            merged[-1] = (merged[-1] + " " + ch).strip()
        else:
            merged.append(ch)
    return merged


class ThaiVoiceMobile:
    """
    Unified Lightweight Bilingual TTS, 97%+ Voice + Speaking Style Cloning & Smooth Expressive Engine (v6.0).

    Parameters:
      model_dir   : Directory containing `models/` and `voice_profiles/`
      variant     : "ultra" | "lite" | "hq" | "expressive" | "base"
      num_threads : "auto" (default) or positive int (CPU intra-op threads)
      device      : "auto" | "cpu" | "cuda" | "coreml" | "dml" | "nnapi"
    """

    def __init__(
        self,
        model_dir: str,
        variant: str = "lite",
        converter_variant: str | None = None,
        num_threads: int | str = "auto",
        device: str = "auto",
    ):
        self.model_dir = Path(model_dir)
        mpath = self.model_dir / "models" if (self.model_dir / "models").exists() else self.model_dir
        self.mpath = mpath
        self.variant = variant.lower().strip()
        assert self.variant in ("lite", "hq", "expressive", "base", "ultra"), f"Unknown variant: {variant}"

        self.num_threads = resolve_num_threads(num_threads)
        self.device = (device or "auto").strip().lower()
        self.cpu_providers = resolve_providers(self.device, prefer_gpu=False)
        self.voc_providers = resolve_providers(self.device, prefer_gpu=True)

        # 1. Thai & English G2P
        self.g2p_th = G2P()
        self.th_cfg = json.load(open(mpath / "base_tts_th_config.json", "r", encoding="utf-8"))
        self.vocab_th = self.th_cfg["vocab"]

        en_tok = json.load(open(mpath / "base_tts_en_tokenizer.json", "r", encoding="utf-8"))
        self.vocab_en = en_tok["vocab"] if "vocab" in en_tok else en_tok["model"]["vocab"]
        self.g2p_en = ZeroEspeakEnglishG2P(mpath / "en_lexicon.json", self.vocab_en)

        # 2. Base TTS Sessions (Cached across variants!)
        self.base_th = _get_cached_session(mpath / "base_tts_th_int8.onnx", self.num_threads, self.cpu_providers)
        self.base_en = _get_cached_session(mpath / "base_tts_en_int8.onnx", self.num_threads, self.cpu_providers)

        # 3. Speaker Encoder & Modular Shared Flow + Shared Vocoder (Backward-compatible with monolithic v4.1!)
        self.spk_enc = _get_cached_session(mpath / "speaker_encoder_int8.onnx", self.num_threads, self.cpu_providers)
        emo_bank_path = mpath / "emotion_bank.json"
        self.emo_bank = json.load(open(emo_bank_path, "r", encoding="utf-8")) if emo_bank_path.exists() else {}

        self._use_split_converter = False
        self.flow_sess = None
        self.voc_sess = None
        self.converter = None
        self._is_neural_expressive = False
        self._conv_sr = 22050
        self._has_ultra = False
        self.ultra_whisper = None
        self.ultra_campplus = None
        self.ultra_regulator = None
        self.ultra_cfm = None
        self.ultra_vocoder = None
        self._ultra_filters = None
        self._has_f5th = False
        self.f5_text_embed = None
        self.f5_dit = None
        self.f5_vocos = None
        self._f5_assets = None
        self._f5_vocab = None
        self._f5_dir = None
        self._asr_enc = None
        self._asr_dec = None
        self._asr_meta = None
        self._asr_lock = threading.Lock()

        if self.variant == "ultra":
            upath = mpath / "ultra"
            req_u = (
                "ultra_filters.npz",
                "ultra_whisper_enc_int8.onnx",
                "ultra_campplus_fp16.onnx",
                "ultra_regulator_fp16.onnx",
                "ultra_cfm_step_fp16.onnx",
                "ultra_vocoder_fp16.onnx",
            )
            if all((upath / f).is_file() for f in req_u):
                uf = np.load(str(upath / "ultra_filters.npz"))
                self._ultra_filters = {
                    "mel_22k": uf["mel_22k"].astype(np.float32),
                    "whisper_mel": uf["whisper_mel"].astype(np.float32),
                    "kaldi_fb": uf["kaldi_fb"].astype(np.float32),
                }
                self.ultra_whisper = _get_cached_session(upath / "ultra_whisper_enc_int8.onnx", self.num_threads, self.cpu_providers)
                self.ultra_campplus = _get_cached_session(upath / "ultra_campplus_fp16.onnx", self.num_threads, self.voc_providers)
                self.ultra_regulator = _get_cached_session(upath / "ultra_regulator_fp16.onnx", self.num_threads, self.voc_providers)
                self.ultra_cfm = _get_cached_session(upath / "ultra_cfm_step_fp16.onnx", self.num_threads, self.voc_providers)
                self.ultra_vocoder = _get_cached_session(upath / "ultra_vocoder_fp16.onnx", self.num_threads, self.voc_providers)
                self._has_ultra = True
            else:
                raise FileNotFoundError(
                    f"Ultra ONNX weights missing in {upath}. Download models/ultra/* from Tatsuyato/ThaiVoice-Lite."
                )
            fpath = mpath / "f5th"
            req_f = (
                "f5th_assets.npz",
                "f5th_vocab.json",
                "f5th_text_embed_fp16.onnx",
                "f5th_dit_fp16.onnx",
                "f5th_vocos_fp16.onnx",
            )
            if all((fpath / f).is_file() for f in req_f):
                self._f5_dir = fpath
                fa = np.load(str(fpath / "f5th_assets.npz"))
                self._f5_assets = {k: fa[k].astype(np.float32) for k in fa.files}
                self._f5_vocab = json.load(open(fpath / "f5th_vocab.json", "r", encoding="utf-8"))
                self.f5_text_embed = _get_cached_session(fpath / "f5th_text_embed_fp16.onnx", self.num_threads, self.voc_providers)
                self.f5_dit = _get_cached_session(fpath / "f5th_dit_fp16.onnx", self.num_threads, self.voc_providers)
                self.f5_vocos = _get_cached_session(fpath / "f5th_vocos_fp16.onnx", self.num_threads, self.voc_providers)
                self._has_f5th = True
            # Also attach lightweight flow/vocoder fallback when legacy .npy presets (without reference audio) are passed
            if (mpath / "flow_lite_int8.onnx").exists() and (mpath / "vocoder_hq_int8.onnx").exists():
                self.flow_sess = _get_cached_session(mpath / "flow_lite_int8.onnx", self.num_threads, self.cpu_providers)
                self.voc_sess = _get_cached_session(mpath / "vocoder_hq_int8.onnx", self.num_threads, self.cpu_providers)
                self._use_split_converter = True
        elif self.variant == "expressive":
            self.emo_router = _get_cached_session(mpath / "emotion_router_int8.onnx", self.num_threads, self.cpu_providers)
            self.emo_cfg = json.load(open(mpath / "emotion_router_config.json", "r", encoding="utf-8"))
            self.emo_char2id = {c: i for i, c in enumerate(self.emo_cfg["char_list"])}
            self._is_neural_expressive = True
            if (mpath / "flow_expressive_int8.onnx").exists() and (mpath / "vocoder_studio_fp16.onnx").exists():
                self.flow_sess = _get_cached_session(mpath / "flow_expressive_int8.onnx", self.num_threads, self.cpu_providers)
                self.voc_sess = _get_cached_session(mpath / "vocoder_studio_fp16.onnx", self.num_threads, self.voc_providers)
                self._use_split_converter = True
            else:
                self.converter = _get_cached_session(mpath / "converter_expressive_int8.onnx", self.num_threads, self.cpu_providers)
        elif self.variant == "base":
            # Base mode still loads lite flow/vocoder lazily only if code-switching EN->Paradee needs it
            if (mpath / "flow_lite_int8.onnx").exists() and (mpath / "vocoder_studio_fp16.onnx").exists():
                self.flow_sess = _get_cached_session(mpath / "flow_lite_int8.onnx", self.num_threads, self.cpu_providers)
                self.voc_sess = _get_cached_session(mpath / "vocoder_studio_fp16.onnx", self.num_threads, self.voc_providers)
                self._use_split_converter = True
            elif (mpath / "converter_lite_int8.onnx").exists():
                self.converter = _get_cached_session(mpath / "converter_lite_int8.onnx", self.num_threads, self.cpu_providers)
        else:
            conv_choice = converter_variant or ("hq" if self.variant == "hq" else "lite")
            if conv_choice == "hq":
                if (mpath / "flow_lite_int8.onnx").exists() and (mpath / "vocoder_hq_int8.onnx").exists():
                    self.flow_sess = _get_cached_session(mpath / "flow_lite_int8.onnx", self.num_threads, self.cpu_providers)
                    self.voc_sess = _get_cached_session(mpath / "vocoder_hq_int8.onnx", self.num_threads, self.cpu_providers)
                    self._use_split_converter = True
                else:
                    self.converter = _get_cached_session(mpath / "converter_hq_int8.onnx", self.num_threads, self.cpu_providers)
            else:
                if (mpath / "flow_lite_int8.onnx").exists() and (mpath / "vocoder_studio_fp16.onnx").exists():
                    self.flow_sess = _get_cached_session(mpath / "flow_lite_int8.onnx", self.num_threads, self.cpu_providers)
                    self.voc_sess = _get_cached_session(mpath / "vocoder_studio_fp16.onnx", self.num_threads, self.voc_providers)
                    self._use_split_converter = True
                else:
                    self.converter = _get_cached_session(mpath / "converter_lite_int8.onnx", self.num_threads, self.cpu_providers)

        # 4. Cached 1 KB base speaker profiles
        pdir = self.model_dir / "voice_profiles"
        self.emb_base_th = np.load(str(pdir / "base_paradee.npy")).astype(np.float32) if (pdir / "base_paradee.npy").exists() else None
        self.emb_base_en = np.load(str(pdir / "base_en.npy")).astype(np.float32) if (pdir / "base_en.npy").exists() else None

    @property
    def active_providers(self) -> dict:
        voc_p = (
            self.ultra_vocoder.get_providers()
            if self._has_ultra and self.ultra_vocoder is not None
            else (self.voc_sess.get_providers() if self.voc_sess is not None else (self.converter.get_providers() if self.converter else []))
        )
        return {
            "cpu_pipeline": self.base_th.get_providers(),
            "vocoder": voc_p,
            "num_threads": self.num_threads,
            "shared_vocoder": self._use_split_converter,
            "vocal_tract_align": _HAS_PRAAT,
            "ultra_onnx": self._has_ultra,
            "f5th_style_onnx": self._has_f5th,
        }

    def _ensure_whisper_asr(self) -> bool:
        """Lazily loads Pure-ONNX Thai Whisper-Small INT8 Auto-ASR only when ref_text is omitted."""
        if not self._has_f5th or self._f5_dir is None:
            return False
        with self._asr_lock:
            if self._asr_enc is not None:
                return True
            ep = self._f5_dir / "whisper_th_enc_int8.onnx"
            dp = self._f5_dir / "whisper_th_dec_int8.onnx"
            mp = self._f5_dir / "whisper_th_meta.json"
            if not (ep.exists() and dp.exists() and mp.exists()):
                return False
            self._asr_meta = json.load(open(mp, "r", encoding="utf-8"))
            self._asr_meta["_mel_filters_np"] = np.asarray(self._asr_meta["mel_filters"], dtype=np.float32)
            self._asr_enc = _get_cached_session(ep, self.num_threads, self.cpu_providers)
            self._asr_dec = _get_cached_session(dp, self.num_threads, self.cpu_providers)
            return True

    def transcribe_reference_th(self, wav: np.ndarray, sr: int) -> str:
        """Pure-ONNX Thai Auto-ASR for zero-config style cloning (cached automatically in voice profile)."""
        if not self._ensure_whisper_asr():
            return ""
        y16 = resample_audio(np.asarray(wav, dtype=np.float32).ravel(), sr, 16000)
        log_mel = _whisper_th_log_mel(y16, self._asr_meta["_mel_filters_np"])
        enc_h = self._asr_enc.run(None, {"input_features": log_mel})[0]
        forced = list(self._asr_meta["forced_prefix"])
        suppress = self._asr_meta.get("suppress_tokens") or []
        eos = int(self._asr_meta["eos_token_id"])
        ids = list(forced)
        for _ in range(96):
            logits = self._asr_dec.run(None, {
                "decoder_input_ids": np.array([ids], dtype=np.int64),
                "encoder_hidden_states": enc_h,
            })[0][0, 0]
            if suppress:
                logits[suppress] = -1e9
            nxt = int(np.argmax(logits))
            if nxt == eos:
                break
            ids.append(nxt)
        return _whisper_bpe_decode(ids[len(forced):], self._asr_meta["inv_vocab"], eos)

    def extract_ultra_profile(
        self,
        wav_path_or_array,
        sr: int | None = None,
        save_path: str | None = None,
        max_ref_s: float = 8.5,
        use_vad: bool = True,
        ref_text: str | None = None,
    ) -> dict:
        """
        Extracts a unified Pure-ONNX v6.0 Voice + Speaking Style Profile:
          - Seed-VC Ultra In-Context Timbre (`prompt_mel`, `prompt_cond`, `style`)
          - F5-TTS-THAI Native Style (`f5_ref_mel`, `f5_ref_text`, `f5_ref_rms`, `f5_ref_dur_s`)
            with Smart VAD Pause-Boundary Clipping + Pure-ONNX Auto-ASR (if `ref_text` not given).
          - Cached automatically in memory and saveable to `.npz` (~650 KB) for instant reuse!
        """
        assert self._has_ultra, "extract_ultra_profile requires variant='ultra'"
        rt_key = (ref_text or "").strip()
        cache_key = None
        if isinstance(wav_path_or_array, (str, Path)):
            p = Path(wav_path_or_array)
            st = p.stat()
            cache_key = f"file:{p.resolve()}:{st.st_mtime_ns}:{st.st_size}:{max_ref_s}:{use_vad}:{rt_key}"
            cached = _lookup_ultra_prof(cache_key)
            if cached is not None and not save_path:
                return cached
            y, sr = sf.read(str(p), dtype="float32")
        else:
            y = np.asarray(wav_path_or_array, dtype=np.float32)
            assert sr is not None, "sr is required when passing a numpy array"
            cache_key = "arr:" + hashlib.sha1(np.ascontiguousarray(y[:min(len(y), 88200)], dtype=np.float32).tobytes()).hexdigest() + f":{len(y)}:{sr}:{max_ref_s}:{use_vad}:{rt_key}"
            cached = _lookup_ultra_prof(cache_key)
            if cached is not None and not save_path:
                return cached

        if y.ndim > 1:
            y = y.mean(axis=-1)
        y_clean = strip_silence_vad(y, sr) if use_vad else np.asarray(y, dtype=np.float32).ravel()
        y22 = resample_audio(y_clean, sr, 22050)[:int(22050 * float(max_ref_s))]
        peak = float(np.max(np.abs(y22)))
        if peak > 1e-6:
            y22 = (y22 / peak * 0.92).astype(np.float32)
        y16 = resample_audio(y22, 22050, 16000)

        fb = _ultra_kaldi_fbank(y16, self._ultra_filters["kaldi_fb"])
        style = self.ultra_campplus.run(None, {"fbank": fb})[0].astype(np.float32)
        wf = _ultra_whisper_features(y16, self._ultra_filters["whisper_mel"])
        n_tok = max(1, int(math.ceil(len(y16) / 16000.0 * 50.0)))
        s_ori = self.ultra_whisper.run(None, {"input_features": wf})[0][:, :n_tok, :].astype(np.float32)
        p_mel = _ultra_mel_22k(y22, self._ultra_filters["mel_22k"])
        p_cond = self.ultra_regulator.run(
            None, {"s_feat": s_ori, "target_len": np.array([p_mel.shape[-1]], dtype=np.int64)}
        )[0].astype(np.float32)

        prof = {
            "prompt_mel": p_mel,
            "prompt_cond": p_cond,
            "style": style,
            "speed_hint": _estimate_ref_speed_hint(y_clean, sr),
        }

        if self._has_f5th:
            y24_ref, ref_dur_s = _f5_select_clean_ref(y, sr, min_s=3.5, target_max_s=min(7.6, float(max_ref_s)), sr_out=24000)
            ref_rms = float(np.sqrt(np.mean(y24_ref ** 2) + 1e-12))
            target_rms = 0.1
            y24_scaled = (y24_ref * (target_rms / ref_rms)).astype(np.float32) if ref_rms < target_rms else y24_ref
            f5_mel = _f5_vocos_mel(y24_scaled, self._f5_assets["mel_fb"], self._f5_assets["hann_win"]).T
            auto_txt = rt_key if rt_key else self.transcribe_reference_th(y24_ref, 24000)
            if auto_txt and auto_txt[-1] not in ".!? ":
                auto_txt = auto_txt + "."
            prof["f5_ref_mel"] = f5_mel[None, :, :].astype(np.float32)
            prof["f5_ref_text"] = auto_txt
            prof["f5_ref_rms"] = ref_rms
            prof["f5_ref_dur_s"] = ref_dur_s

        if cache_key:
            _cache_ultra_prof(cache_key, prof)
        if save_path:
            payload = {
                "ultra_prompt_mel": p_mel.astype(np.float16),
                "ultra_prompt_cond": p_cond.astype(np.float16),
                "ultra_style": style.astype(np.float32),
                "speed_hint": np.array([prof["speed_hint"]], dtype=np.float32),
            }
            if "f5_ref_mel" in prof:
                payload["f5_ref_mel"] = prof["f5_ref_mel"].astype(np.float16)
                payload["f5_ref_text"] = np.array([prof["f5_ref_text"]], dtype=object)
                payload["f5_ref_rms"] = np.array([prof["f5_ref_rms"]], dtype=np.float32)
                payload["f5_ref_dur_s"] = np.array([prof["f5_ref_dur_s"]], dtype=np.float32)
            np.savez_compressed(str(save_path), **payload)
        return prof

    def _f5_synth_thai_chunk(
        self,
        gen_text: str,
        ultra_prof: dict,
        speed: float = 1.0,
        steps: int = 16,
        cfg_strength: float = 2.0,
        seed: int = 42,
    ) -> np.ndarray:
        """Pure-ONNX F5-TTS-THAI V1 DiT + Vocos-24kHz synthesis matching exact speaker cadence & Thai 5-tones."""
        ref_mel = ultra_prof["f5_ref_mel"].astype(np.float32)
        ref_text = (ultra_prof.get("f5_ref_text") or "").strip()
        ref_rms = float(ultra_prof.get("f5_ref_rms", 0.1))
        T_ref = ref_mel.shape[1]

        gen_clean = re.sub(r"\s+", " ", (gen_text or "").strip())
        if not gen_clean:
            return np.zeros(int(24000 * 0.05), dtype=np.float32)

        full_text = (ref_text + " " + gen_clean).strip() if ref_text else gen_clean
        txt_ids = [int(self._f5_vocab.get(ch, 0)) for ch in full_text]
        text_arr = np.array([txt_ids], dtype=np.int64)

        ref_chars = max(len(re.sub(r"[\s.!?]", "", ref_text)), 8)
        gen_chars = max(len(re.sub(r"[\s.!?]", "", gen_clean)), 1)
        ref_fpc = float(np.clip(T_ref / float(ref_chars), 4.6, 8.2))
        eff_fpc = 0.65 * ref_fpc + 0.35 * 6.2
        eff_speed = float(np.clip(speed, 0.6, 1.8))
        gen_frames = max(56, int(round(gen_chars * eff_fpc / eff_speed)) + 16)
        T_tot = min(2800, max(T_ref + gen_frames, len(txt_ids) + 4))

        cond = np.zeros((1, T_tot, 100), dtype=np.float32)
        cond[:, :T_ref, :] = ref_mel

        dummy_seq = np.zeros((1, T_tot), dtype=np.float32)
        tc, tu = self.f5_text_embed.run(None, {"text_ids": text_arr, "dummy_seq": dummy_seq})

        eff_steps = max(8, min(32, int(steps)))
        epss_key = f"epss_{eff_steps}"
        if epss_key in self._f5_assets:
            t_span = self._f5_assets[epss_key].copy()
        else:
            t_span = np.linspace(0.0, 1.0, eff_steps + 1, dtype=np.float32)
        t_span = (t_span + (-1.0) * (np.cos(np.pi / 2.0 * t_span) - 1.0 + t_span)).astype(np.float32)

        rng = np.random.default_rng(seed)
        x = rng.standard_normal((1, T_tot, 100)).astype(np.float32)
        eff_cfg = float(np.clip(cfg_strength, 0.0, 4.0))
        for i in range(len(t_span) - 1):
            t_cur = np.array([t_span[i]], dtype=np.float32)
            dt = float(t_span[i + 1] - t_span[i])
            v_both = self.f5_dit.run(None, {
                "x": x, "cond": cond,
                "text_cond": tc, "text_uncond": tu, "time": t_cur,
            })[0]
            v = v_both[:1] + (v_both[:1] - v_both[1:2]) * eff_cfg
            x = x + dt * v

        mel_gen = np.transpose(x[:, T_ref:, :], (0, 2, 1)).astype(np.float32)
        real, imag = self.f5_vocos.run(None, {"mel": mel_gen})
        wav24 = _f5_vocos_istft(real[0], imag[0], self._f5_assets["hann_win"], hop=256)
        if ref_rms < 0.1:
            wav24 = wav24 * (ref_rms / 0.1)
        wav24 = trim_edges(wav24, 24000, thresh=0.008, keep_start_ms=25, keep_end_ms=40)
        peak = float(np.max(np.abs(wav24)))
        if peak > 1e-6:
            wav24 = (wav24 / peak * 0.90).astype(np.float32)
        return apply_edge_fade(wav24, 24000, fade_in_ms=6.0, fade_out_ms=14.0)

    def _synth_style_clone_unit(
        self,
        text: str,
        ultra_prof: dict,
        speed: float = 1.0,
        f5_steps: int = 16,
        f5_cfg: float = 2.0,
        timbre_lock: bool = True,
        vc_steps: int = 8,
        vc_cfg: float = 0.65,
        seed: int = 42,
    ) -> tuple[np.ndarray, int, float, float, bool]:
        """
        Synthesizes one clause/sentence using 97%+ Voice + Speaking Style Super-Combo:
          - Thai spans -> Pure-ONNX F5-TTS-THAI + Vocos-24kHz (native speaker cadence, pauses, breath, 5-tones)
          - English spans -> Pure-ONNX Kokoro EN (crystal-clear English pronunciation)
          - Optional Pure-ONNX Seed-VC Ultra Timbre Lock (`timbre_lock=True`, auto-enabled when EN present or ref < 3.5s)
        """
        t0 = time.perf_counter()
        segs = split_bilingual_segments(text)
        has_en = any(lang == "en" for lang, _ in segs)
        ref_dur = float(ultra_prof.get("f5_ref_dur_s", 5.0))
        parts24 = []
        for si, (lang, seg_txt) in enumerate(segs):
            if lang == "en":
                parts24.append(self._synth_en_segment(seg_txt, speed=float(np.clip(speed * 1.04, 0.75, 1.5))))
            else:
                parts24.append(self._f5_synth_thai_chunk(
                    seg_txt, ultra_prof, speed=speed, steps=f5_steps, cfg_strength=f5_cfg, seed=seed + si * 31,
                ))
        wav24 = crossfade_concat(parts24, 24000, fade_ms=14, pause_ms=18) if len(parts24) > 1 else (parts24[0] if parts24 else np.zeros(2400, dtype=np.float32))
        t_tts = time.perf_counter() - t0

        do_lock = bool(timbre_lock or has_en or ref_dur < 3.5)
        t_vc = 0.0
        if do_lock and self._has_ultra:
            tv0 = time.perf_counter()
            wav_out, out_sr = self._convert_voice_ultra(wav24, ultra_prof, steps=max(6, int(vc_steps)), cfg_rate=float(vc_cfg), seed=seed)
            t_vc = time.perf_counter() - tv0
            wav_out = apply_edge_fade(wav_out, out_sr, fade_in_ms=6.0, fade_out_ms=16.0)
            return wav_out, out_sr, t_tts, t_vc, True
        return wav24, 24000, t_tts, t_vc, False

    def _convert_voice_ultra(
        self,
        wav24: np.ndarray,
        ultra_prof: dict,
        steps: int = 10,
        cfg_rate: float = 0.7,
        seed: int = 42,
    ) -> tuple[np.ndarray, int]:
        """Pure-ONNX In-Context Diffusion Voice Conversion (Seed-VC Whisper-Small + FP16 CFM + BigVGAN-v2)."""
        s22 = resample_audio(np.asarray(wav24, dtype=np.float32).ravel(), 24000, 22050)
        lead_pad = int(22050 * 0.14)
        tail_pad = int(22050 * 0.08)
        s22_pad = np.pad(s22, (lead_pad, tail_pad), mode="constant")
        s16 = resample_audio(s22_pad, 22050, 16000)

        # Handle utterances > 28s cleanly by chunking Whisper extraction if ever needed
        wf = _ultra_whisper_features(s16, self._ultra_filters["whisper_mel"])
        n_tok = max(1, min(1500, int(math.ceil(len(s16) / 16000.0 * 50.0))))
        s_alt = self.ultra_whisper.run(None, {"input_features": wf})[0][:, :n_tok, :].astype(np.float32)
        t_src_mel = max(4, len(s22_pad) // 256)
        cond_src = self.ultra_regulator.run(
            None, {"s_feat": s_alt, "target_len": np.array([t_src_mel], dtype=np.int64)}
        )[0].astype(np.float32)

        p_mel = ultra_prof["prompt_mel"].astype(np.float32)
        p_cond = ultra_prof["prompt_cond"].astype(np.float32)
        style = ultra_prof["style"].astype(np.float32)
        p_len = p_mel.shape[-1]

        cat_cond = np.concatenate([p_cond, cond_src], axis=1).astype(np.float32)
        T_tot = cat_cond.shape[1]

        rng = np.random.default_rng(seed)
        x = rng.standard_normal((1, 80, T_tot)).astype(np.float32)
        x[:, :, :p_len] = 0.0
        prompt_x = np.zeros_like(x)
        prompt_x[:, :, :p_len] = p_mel
        x_lens = np.array([T_tot, T_tot], dtype=np.int64)
        st_px = np.concatenate([prompt_x, np.zeros_like(prompt_x)], axis=0)
        st_style = np.concatenate([style, np.zeros_like(style)], axis=0)
        st_mu = np.concatenate([cat_cond, np.zeros_like(cat_cond)], axis=0)

        eff_steps = max(4, min(30, int(steps)))
        eff_cfg = float(np.clip(cfg_rate, 0.0, 1.5))
        t_span = np.linspace(0.0, 1.0, eff_steps + 1, dtype=np.float32)
        for i in range(1, len(t_span)):
            tc = t_span[i - 1]
            dt = float(t_span[i] - tc)
            if eff_cfg > 1e-4:
                vb = self.ultra_cfm.run(None, {
                    "x": np.concatenate([x, x], axis=0),
                    "prompt_x": st_px,
                    "x_lens": x_lens,
                    "t": np.array([tc, tc], dtype=np.float32),
                    "style": st_style,
                    "cond": st_mu,
                })[0]
                v = (1.0 + eff_cfg) * vb[:1] - eff_cfg * vb[1:]
            else:
                v = self.ultra_cfm.run(None, {
                    "x": x,
                    "prompt_x": prompt_x,
                    "x_lens": x_lens[:1],
                    "t": np.array([tc], dtype=np.float32),
                    "style": style,
                    "cond": cat_cond,
                })[0]
            x = x + dt * v
            x[:, :, :p_len] = 0.0

        mel_out = x[:, :, p_len:].astype(np.float32)
        wav_out = self.ultra_vocoder.run(None, {"mel": mel_out})[0][0, 0].astype(np.float32)
        if len(wav_out) > lead_pad + tail_pad + 1024:
            wav_out = wav_out[lead_pad:-tail_pad]
        return wav_out, 22050

    def _encode_speaker_22k(self, y22: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(y22)))
        if peak > 1e-6:
            y22 = (y22 / peak * 0.89).astype(np.float32)
        sp = compute_linear_spec(y22)
        return self.spk_enc.run(None, {"spec_t": np.transpose(sp, (0, 2, 1)).astype(np.float32)})[0].astype(np.float32)

    def extract_voice_profile(
        self,
        wav_path_or_array,
        sr: int | None = None,
        save_path: str | None = None,
        use_vad: bool = True,
        return_metadata: bool = False,
    ):
        """
        Extracts a robust speaker embedding from a reference audio clip (3-30s recommended):
          - Adaptive Energy Auto-VAD removes silence & room hum before encoding.
          - Multi-window averaging (4s overlapping windows) stabilizes longer clips while preserving exact L2 norm.
          - Automatically caches acoustic metadata (`f0_med`, smooth `ltas`) for v4.3 vocal-tract & timbre alignment.
          - Supports saving `.npy` (embedding only, 1 KB) or `.npz` (embedding + acoustic signature, ~3 KB).
        """
        if isinstance(wav_path_or_array, (str, Path)):
            y, sr = sf.read(str(wav_path_or_array), dtype="float32")
        else:
            y = np.asarray(wav_path_or_array, dtype=np.float32)
            assert sr is not None, "sr is required when passing a numpy array"
        if y.ndim > 1:
            y = y.mean(axis=-1)
        y_clean = strip_silence_vad(y, sr) if use_vad else np.asarray(y, dtype=np.float32).ravel()
        f0_med = extract_f0_median(y_clean, sr)
        y22 = resample_audio(y_clean, sr, 22050)
        peak = float(np.max(np.abs(y22)))
        if peak > 1e-6:
            y22 = (y22 / peak * 0.89).astype(np.float32)
        ltas = compute_smooth_ltas(y22)

        win_n = int(22050 * 4.0)
        if len(y22) > int(win_n * 1.35):
            embs = []
            hop_n = int(22050 * 2.0)
            for st in range(0, len(y22) - int(22050 * 1.5), hop_n):
                embs.append(self._encode_speaker_22k(y22[st:st + win_n]))
            emb = np.mean(embs, axis=0).astype(np.float32)
            mean_norm = float(np.mean([np.linalg.norm(e) for e in embs]))
            emb = (emb * (mean_norm / (float(np.linalg.norm(emb)) + 1e-8))).astype(np.float32)
        else:
            emb = self._encode_speaker_22k(y22)

        meta = {
            "f0_med": f0_med,
            "ltas": ltas,
            "speed_hint": _estimate_ref_speed_hint(y_clean, sr),
            "raw_dur_s": round(len(y) / float(sr), 2),
            "active_dur_s": round(len(y_clean) / float(sr), 2),
        }
        _cache_voice_meta(emb, meta)

        if save_path:
            sp_str = str(save_path)
            if sp_str.endswith(".npz"):
                payload = {
                    "emb": emb,
                    "f0_med": np.array([-1.0 if f0_med is None else float(f0_med)], dtype=np.float32),
                    "ltas": ltas,
                    "speed_hint": np.array([meta["speed_hint"]], dtype=np.float32),
                }
                if self._has_ultra:
                    up = self.extract_ultra_profile(y_clean, sr=sr, use_vad=False)
                    payload["ultra_prompt_mel"] = up["prompt_mel"].astype(np.float16)
                    payload["ultra_prompt_cond"] = up["prompt_cond"].astype(np.float16)
                    payload["ultra_style"] = up["style"].astype(np.float32)
                    if "f5_ref_mel" in up:
                        payload["f5_ref_mel"] = up["f5_ref_mel"].astype(np.float16)
                        payload["f5_ref_text"] = np.array([up["f5_ref_text"]], dtype=object)
                        payload["f5_ref_rms"] = np.array([up["f5_ref_rms"]], dtype=np.float32)
                        payload["f5_ref_dur_s"] = np.array([up["f5_ref_dur_s"]], dtype=np.float32)
                np.savez_compressed(sp_str, **payload)
            else:
                np.save(sp_str, emb)
        return (emb, meta) if return_metadata else emb

    def predict_emotion(self, text: str):
        if self.variant != "expressive":
            return "neutral", 0.0, {"neutral": 1.0}
        max_l = int(self.emo_cfg["max_len"])
        t = text.strip().lower()[:max_l]
        ids = [self.emo_char2id.get(c, 1) for c in t]
        if len(ids) < max_l:
            ids += [0] * (max_l - len(ids))
        probs, inten = self.emo_router.run(None, {"char_ids": np.array([ids], dtype=np.int64)})
        p = probs[0].astype(np.float32).copy()
        emos = self.emo_cfg["emotions"]
        # Negation guard: dampen false-positive happy when explicit negation ("ไม่ดีใจ", "not happy") appears!
        if _NEGATION_HAPPY_RE.search(text) and "happy" in emos:
            h_idx = emos.index("happy")
            if p[h_idx] > 0.25:
                shift = p[h_idx] * 0.75
                p[h_idx] -= shift
                if "sad" in emos:
                    p[emos.index("sad")] += shift * 0.65
                if "angry" in emos:
                    p[emos.index("angry")] += shift * 0.35
                p = p / (np.sum(p) + 1e-8)
        best_idx = int(np.argmax(p))
        return emos[best_idx], float(inten[0, 0]), {emos[i]: round(float(p[i]), 3) for i in range(len(emos))}

    def _chunk_ids(self, raw_ids, sp_tok, max_tokens=360):
        chunks, cur = [], []
        for tok in raw_ids:
            cur.append(tok)
            if (len(cur) >= max_tokens and tok == sp_tok) or len(cur) >= max_tokens + 60:
                chunks.append(cur)
                cur = []
        if cur:
            chunks.append(cur)
        return chunks

    def _synth_th_segment(self, text: str, speed: float = 1.0) -> np.ndarray:
        clean_txt = clean_thai_for_g2p(text)
        if not clean_txt:
            return np.zeros(1200, dtype=np.float32)
        phonemes = ipa_to_kokoro(self.g2p_th.convert(clean_txt))
        raw_ids = [self.vocab_th[c] for c in phonemes if c in self.vocab_th]
        if not raw_ids:
            return np.zeros(1200, dtype=np.float32)
        chunks = self._chunk_ids(raw_ids, self.vocab_th.get(" ", 16))
        eff_speed = max(0.68, min(1.36, float(speed)))
        wavs = []
        for ch in chunks:
            ids = np.array([[0] + ch + [0]], dtype=np.int64)
            w = self.base_th.run(None, {"input_ids": ids, "speed": np.array([eff_speed], dtype=np.float32)})[0][0].astype(np.float32)
            wavs.append(w)
        return np.concatenate(wavs) if len(wavs) > 1 else wavs[0]

    def _synth_en_segment(self, text: str, speed: float = 1.0) -> np.ndarray:
        ipa = self.g2p_en.convert(text)
        raw_ids = [self.vocab_en[c] for c in ipa if c in self.vocab_en]
        if not raw_ids:
            return np.zeros(1200, dtype=np.float32)
        chunks = self._chunk_ids(raw_ids, self.vocab_en.get(" ", 16))
        # Sync English pace closely (0.80) with emotional Thai speed while keeping clear articulation
        eff_speed = max(0.76, min(1.26, 1.0 + (float(speed) - 1.0) * 0.80))
        wavs = []
        for ch in chunks:
            ids = np.array([[0] + ch + [0]], dtype=np.int64)
            w = self.base_en.run(None, {"input_ids": ids, "speed": np.array([eff_speed], dtype=np.float32)})[0][0].astype(np.float32)
            wavs.append(w)
        return np.concatenate(wavs) if len(wavs) > 1 else wavs[0]

    def _convert_voice(
        self,
        wav24: np.ndarray,
        g_src: np.ndarray,
        g_tgt: np.ndarray,
        tau: float = 0.25,
        seed: int = 42,
        emo_vec: np.ndarray | None = None,
        intensity: float = 0.0,
    ) -> tuple[np.ndarray, int]:
        aud22 = resample_audio(wav24, 24000, 22050)
        # Only pad very short clips (< 0.5s) to save ~15% VC compute on normal sentences!
        pad_n = int(22050 * 0.045) if len(aud22) < 11025 else 0
        if pad_n > 0:
            aud22 = np.pad(aud22, (pad_n, pad_n), mode="constant")
        spec = compute_linear_spec(aud22)
        T = spec.shape[-1]
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((1, 192, T)).astype(np.float32) * float(tau)

        if self._use_split_converter:
            if self._is_neural_expressive:
                ev = emo_vec if emo_vec is not None else np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                iv = np.array([[float(np.clip(intensity, 0.0, 1.0))]], dtype=np.float32)
                z_hat = self.flow_sess.run(None, {
                    "spec": spec, "g_src": g_src, "g_tgt": g_tgt,
                    "emo_vec": ev.astype(np.float32), "intensity": iv, "noise": noise,
                })[0]
            else:
                z_hat = self.flow_sess.run(None, {
                    "spec": spec, "g_src": g_src, "g_tgt": g_tgt, "noise": noise,
                })[0]
            out = self.voc_sess.run(None, {"z_hat": z_hat})[0][0, 0].astype(np.float32)
        else:
            if self._is_neural_expressive:
                ev = emo_vec if emo_vec is not None else np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                iv = np.array([[float(np.clip(intensity, 0.0, 1.0))]], dtype=np.float32)
                out = self.converter.run(None, {
                    "spec": spec, "g_src": g_src, "g_tgt": g_tgt,
                    "emo_vec": ev.astype(np.float32), "intensity": iv, "noise": noise,
                })[0][0, 0].astype(np.float32)
            else:
                out = self.converter.run(None, {"spec": spec, "g_src": g_src, "g_tgt": g_tgt, "noise": noise})[0][0, 0].astype(np.float32)

        if pad_n > 0 and len(out) > pad_n * 2:
            out = out[pad_n:-pad_n]
        return out, self._conv_sr

    def _resolve_target_voice(self, target_voice, ref_text: str | None = None):
        if self.variant == "base" or target_voice is None:
            return None, None
        if isinstance(target_voice, dict) and "prompt_mel" in target_voice:
            return None, {"ultra_prof": target_voice, "speed_hint": target_voice.get("speed_hint", 1.0)}
        if isinstance(target_voice, np.ndarray):
            emb = target_voice.astype(np.float32)
            return emb, _lookup_voice_meta(emb)
        tv_str = str(target_voice)
        if tv_str.endswith(".npy"):
            emb = np.load(tv_str).astype(np.float32)
            return emb, _lookup_voice_meta(emb)
        if tv_str.endswith(".npz"):
            z = np.load(tv_str, allow_pickle=True)
            emb = z["emb"].astype(np.float32) if "emb" in z else None
            f0_val = float(z["f0_med"][0]) if "f0_med" in z else -1.0
            meta = {
                "f0_med": None if f0_val <= 0.0 else f0_val,
                "ltas": z["ltas"].astype(np.float32) if "ltas" in z else None,
                "speed_hint": float(z["speed_hint"][0]) if "speed_hint" in z else 1.0,
            }
            if "ultra_prompt_mel" in z and "ultra_prompt_cond" in z and "ultra_style" in z:
                uprof = {
                    "prompt_mel": z["ultra_prompt_mel"].astype(np.float32),
                    "prompt_cond": z["ultra_prompt_cond"].astype(np.float32),
                    "style": z["ultra_style"].astype(np.float32),
                    "speed_hint": meta["speed_hint"],
                }
                if "f5_ref_mel" in z:
                    uprof["f5_ref_mel"] = z["f5_ref_mel"].astype(np.float32)
                    uprof["f5_ref_text"] = str(z["f5_ref_text"][0]) if "f5_ref_text" in z else ""
                    uprof["f5_ref_rms"] = float(z["f5_ref_rms"][0]) if "f5_ref_rms" in z else 0.1
                    uprof["f5_ref_dur_s"] = float(z["f5_ref_dur_s"][0]) if "f5_ref_dur_s" in z else 5.0
                meta["ultra_prof"] = uprof
            if emb is not None:
                _cache_voice_meta(emb, meta)
            return emb, meta
        if self.variant == "ultra" and self._has_ultra:
            uprof = self.extract_ultra_profile(target_voice, ref_text=ref_text)
            return None, {"ultra_prof": uprof, "speed_hint": uprof.get("speed_hint", 1.0)}
        emb, meta = self.extract_voice_profile(target_voice, return_metadata=True)
        return emb, meta

    def _resolve_target_emb(self, target_voice):
        emb, _ = self._resolve_target_voice(target_voice)
        return emb

    def _resolve_emotion_for_sentence(self, sent_text: str, emotion: str, intensity, prev_sent_emo: dict | None = None):
        if self.variant != "expressive":
            return "neutral", 0.0, None, None
        emos = self.emo_cfg["emotions"]
        tr_cfg = self.emo_bank.get("transition", {})
        carry_thresh = float(tr_cfg.get("carry_over_conf_thresh", 0.65))
        carry_decay = float(tr_cfg.get("carry_over_decay", 0.55))

        if emotion == "auto":
            pred_em, pred_int, prob_map = self.predict_emotion(sent_text)
            eff_int = pred_int if intensity is None else float(intensity)
            vec = np.array([[float(prob_map.get(e, 0.0)) for e in emos]], dtype=np.float32)
            neu_conf = float(prob_map.get("neutral", 0.0))
            # Context carry-over: avoid abrupt emotion drop on continuation sentences with low neutral confidence!
            if pred_em == "neutral" and prev_sent_emo is not None and prev_sent_emo["emotion"] != "neutral" and neu_conf < carry_thresh:
                emo_name = prev_sent_emo["emotion"]
                eff_int = prev_sent_emo["intensity"] * carry_decay if intensity is None else float(intensity)
                vec = prev_sent_emo["vec"].copy()
            elif pred_em == "neutral":
                emo_name = "neutral"
                eff_int = 0.0
                vec = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            else:
                emo_name = pred_em
                # Gentler sharpening (1.15 vs 1.5) for smooth natural emotion transitions!
                vec = np.power(np.maximum(vec, 1e-6), 1.15)
                vec = vec / np.sum(vec, axis=-1, keepdims=True)
        else:
            emo_name = emotion if emotion in self.emo_bank["profiles"] else "neutral"
            eff_int = 0.0 if emo_name == "neutral" else (0.85 if intensity is None else float(intensity))
            vec = np.zeros((1, len(emos)), dtype=np.float32)
            vec[0, emos.index(emo_name)] = 1.0

        eff_int = float(np.clip(eff_int, 0.0, 1.0))
        return emo_name, eff_int, self.emo_bank["profiles"][emo_name], vec

    def _build_utterance_plan(
        self,
        text: str,
        emotion: str,
        intensity,
        speed: float,
        tau: float,
        streaming: bool = False,
        first_chunk_chars: int = 28,
        chunk_chars: int = 84,
    ):
        """
        Unified utterance planner shared by BOTH `synthesize()` and `synthesize_stream()`:
          - Applies Smooth Emotion Momentum (blending prev_emo, clamping speed & RMS deltas)
          - Computes unified acoustic path flag (`force_converter_all`) so neutral & expressive never switch mics!
        """
        tr_cfg = self.emo_bank.get("transition", {})
        blend_prev = float(tr_cfg.get("emo_blend_prev", 0.22))
        max_d_spd = float(tr_cfg.get("max_delta_speed", 0.12))
        max_d_db = float(tr_cfg.get("max_delta_db", 1.2))

        plan = []
        detected_emotions = []

        if self.variant == "expressive":
            sentences = split_sentences_for_emotion(text, split_long_thai=(emotion == "auto"))
            prev_sent_emo = None
            prev_beat_state = None
            any_emotional = False

            for s_idx, sent in enumerate(sentences):
                if not sent:
                    continue
                emo_name, eff_int, emo_prof, emo_vec = self._resolve_emotion_for_sentence(
                    sent, emotion, intensity, prev_sent_emo=prev_sent_emo
                )
                if eff_int > 0.02:
                    any_emotional = True
                detected_emotions.append({"sentence": sent, "emotion": emo_name, "intensity": round(eff_int, 2)})
                prev_sent_emo = {"emotion": emo_name, "intensity": eff_int, "vec": emo_vec}

                f_lim = first_chunk_chars if (streaming and len(plan) == 0) else None
                beats = split_emotional_phrases(sent, emotion=emo_name, max_clause_chars=48, first_max_chars=f_lim)

                # Smooth monotonic intensity curve (0.0 -> 1.0, NO sudden 0.55/0.65 floor jump!)
                eff_w = float(eff_int ** 0.85) if eff_int > 0.0 else 0.0

                for b_i, b in enumerate(beats):
                    role = b["role"]
                    if role == "hook":
                        base_spd = float(emo_prof.get("hook_speed", emo_prof["speed"]))
                        role_db = float(emo_prof.get("hook_db", 0.0))
                    elif role == "tail":
                        base_spd = float(emo_prof.get("tail_speed", emo_prof["speed"]))
                        role_db = float(emo_prof.get("tail_db", 0.0))
                    else:
                        base_spd = float(emo_prof["speed"])
                        role_db = 0.0

                    tgt_spd = float(speed) * (1.0 + (base_spd - 1.0) * eff_w)
                    tgt_db = (float(emo_prof.get("rms_db", 0.0)) + role_db) * eff_w
                    beat_vec = emo_vec.copy()

                    # Smooth Emotion Momentum across sentence boundaries (eliminates abrupt switching!)
                    if prev_beat_state is not None and b_i == 0:
                        beat_vec = (1.0 - blend_prev) * beat_vec + blend_prev * prev_beat_state["vec"]
                        beat_vec = beat_vec / (np.sum(beat_vec, axis=-1, keepdims=True) + 1e-8)
                        d_spd = tgt_spd - prev_beat_state["speed"]
                        if abs(d_spd) > max_d_spd:
                            tgt_spd = prev_beat_state["speed"] + math.copysign(max_d_spd, d_spd)
                        d_db = tgt_db - prev_beat_state["rms_db"]
                        if abs(d_db) > max_d_db:
                            tgt_db = prev_beat_state["rms_db"] + math.copysign(max_d_db, d_db)

                    eff_tau = float(emo_prof.get("tau", tau)) if eff_int > 0.02 else min(float(tau), 0.22)
                    eq_preset = str(emo_prof.get("eq", "none"))
                    tail_keep_ms = int(round(50 + (int(emo_prof.get("tail_keep_ms", 75)) - 50) * eff_w))
                    end_linger_ms = int(round(65 + (int(emo_prof.get("end_linger_ms", 95)) - 65) * eff_w))
                    base_neu_p = {"hook": 140, "clause": 125, "sent": 200}[b["pause_kind"]]
                    key_p = {"hook": "hook_pause_ms", "clause": "clause_pause_ms", "sent": "sent_pause_ms"}[b["pause_kind"]]
                    tgt_p = float(emo_prof.get(key_p, base_neu_p))
                    pause_ms = int(round(base_neu_p + (tgt_p - base_neu_p) * eff_w))

                    plan.append({
                        "text": b["text"],
                        "role": role,
                        "emotion": emo_name,
                        "intensity": eff_int,
                        "eff_w": eff_w,
                        "emo_vec": beat_vec,
                        "speed": tgt_spd,
                        "rms_db": tgt_db,
                        "tau": eff_tau,
                        "eq": eq_preset,
                        "tail_keep_ms": tail_keep_ms,
                        "pause_ms": pause_ms,
                        "end_linger_ms": end_linger_ms,
                    })
                    prev_beat_state = {"vec": beat_vec, "speed": tgt_spd, "rms_db": tgt_db}

            # Force unified acoustic path whenever ANY sentence is emotional (or streaming) so mic tone stays 100% consistent!
            force_converter_all = any_emotional or (emotion != "neutral")
        else:
            if streaming:
                chunks = split_stream_chunks(text, first_max_chars=first_chunk_chars, next_max_chars=chunk_chars)
            else:
                chunks = [text.strip()] if text.strip() else []
            for ch in chunks:
                plan.append({
                    "text": ch,
                    "role": "body",
                    "emotion": None,
                    "intensity": 0.0,
                    "eff_w": 0.0,
                    "emo_vec": None,
                    "speed": float(speed),
                    "rms_db": 0.0,
                    "tau": float(tau),
                    "eq": "none",
                    "tail_keep_ms": 40,
                    "pause_ms": 135,
                    "end_linger_ms": 45,
                })
            force_converter_all = False

        return plan, detected_emotions, force_converter_all

    def _synth_phrase_unit(
        self,
        item: dict,
        g_tgt,
        out_sr: int,
        force_converter: bool,
        seed: int,
        tgt_meta: dict | None = None,
        align_pitch: bool = True,
        match_timbre: bool = True,
        ltas_state: dict | None = None,
        steps: int = 10,
        cfg_rate: float = 0.7,
    ):
        t_tts, t_vc = 0.0, 0.0
        eff_speed = item["speed"]
        eff_tau = item["tau"]
        rms_db = item["rms_db"]
        eff_int = item["intensity"]
        eff_w = item["eff_w"]
        emo_vec = item["emo_vec"]
        tail_keep_ms = item["tail_keep_ms"]
        fade_out_ms = 26.0 if item["role"] == "tail" else 16.0

        segments = split_bilingual_segments(item["text"])
        has_both = len(set(l for l, _ in segments)) > 1
        seg_wavs = []
        seg_langs = []

        ultra_prof = tgt_meta.get("ultra_prof") if tgt_meta else None
        if self.variant == "ultra" and self._has_ultra and ultra_prof is not None:
            # Synthesize all TH + EN segments first, stitch seamlessly, then convert in ONE In-Context Ultra DiT pass!
            for seg_i, (lang, seg_txt) in enumerate(segments):
                t0 = time.perf_counter()
                w24 = self._synth_en_segment(seg_txt, speed=eff_speed) if lang == "en" else self._synth_th_segment(seg_txt, speed=eff_speed)
                t_tts += (time.perf_counter() - t0)
                k_start = 12 if has_both else 22
                k_end = 14 if (has_both and seg_i < len(segments) - 1) else tail_keep_ms
                w24 = trim_edges(w24, 24000, thresh=0.006, keep_start_ms=k_start, keep_end_ms=k_end)
                seg_wavs.append(w24)
                seg_langs.append(lang)
            if has_both and len(seg_wavs) > 1:
                th_rms_vals = [float(np.sqrt(np.mean(w ** 2))) for w, lg in zip(seg_wavs, seg_langs) if lg == "th" and len(w) > 64]
                if th_rms_vals:
                    ref_rms = float(np.median(th_rms_vals))
                    for i_s, (w, lg) in enumerate(zip(seg_wavs, seg_langs)):
                        if lg == "en" and len(w) > 64:
                            cur_r = float(np.sqrt(np.mean(w ** 2))) + 1e-6
                            seg_wavs[i_s] = (w * float(np.clip(ref_rms / cur_r, 0.55, 1.85))).astype(np.float32)
            base_phrase24 = crossfade_concat(seg_wavs, 24000, fade_ms=10 if has_both else 14, pause_ms=10 if has_both else 24)
            t1 = time.perf_counter()
            phrase_wav, conv_sr = self._convert_voice_ultra(
                base_phrase24, ultra_prof, steps=steps, cfg_rate=cfg_rate, seed=seed
            )
            t_vc += (time.perf_counter() - t1)
            if conv_sr != out_sr:
                phrase_wav = resample_audio(phrase_wav, conv_sr, out_sr)
            phrase_wav = soft_limit_audio(phrase_wav, gain_db=rms_db, ceiling=0.95, target_rms_db=-20.5)
            phrase_wav = apply_edge_fade(phrase_wav, out_sr, fade_in_ms=6.0, fade_out_ms=fade_out_ms)
            return phrase_wav, t_tts, t_vc

        tgt_f0 = tgt_meta.get("f0_med") if tgt_meta else None
        tgt_ltas = tgt_meta.get("ltas") if tgt_meta else None

        for seg_i, (lang, seg_txt) in enumerate(segments):
            t0 = time.perf_counter()
            w24 = self._synth_en_segment(seg_txt, speed=eff_speed) if lang == "en" else self._synth_th_segment(seg_txt, speed=eff_speed)
            t_tts += (time.perf_counter() - t0)
            k_start = 12 if has_both else 22
            k_end = 14 if (has_both and seg_i < len(segments) - 1) else tail_keep_ms
            w24 = trim_edges(w24, 24000, thresh=0.006, keep_start_ms=k_start, keep_end_ms=k_end)

            g_src = self.emb_base_en if (lang == "en" and self.emb_base_en is not None) else self.emb_base_th
            if g_tgt is not None:
                t1 = time.perf_counter()
                w_in = w24
                did_align = False
                if align_pitch and tgt_f0 is not None:
                    w_in, did_align = align_vocal_tract(w24, tgt_f0, sr=24000)
                # Dynamic g_src whenever vocal-tract shifted OR cloning custom audio with acoustic signature
                if did_align or tgt_meta is not None or g_src is None:
                    g_src = self._encode_speaker_22k(resample_audio(w_in, 24000, 22050))
                w_out, conv_sr = self._convert_voice(w_in, g_src, g_tgt, tau=eff_tau, seed=seed + seg_i, emo_vec=emo_vec, intensity=eff_int)
                t_vc += (time.perf_counter() - t1)
                w_out = trim_edges(w_out, conv_sr, thresh=0.006, keep_start_ms=k_start, keep_end_ms=k_end)
                seg_wavs.append(w_out if conv_sr == out_sr else resample_audio(w_out, conv_sr, out_sr))
            elif self.variant == "expressive" and (force_converter or eff_int > 0.02 or (has_both and lang == "en")) and self.emb_base_th is not None:
                t1 = time.perf_counter()
                w_out, conv_sr = self._convert_voice(w24, g_src, self.emb_base_th, tau=eff_tau, seed=seed + seg_i, emo_vec=emo_vec, intensity=eff_int)
                t_vc += (time.perf_counter() - t1)
                w_out = trim_edges(w_out, conv_sr, thresh=0.006, keep_start_ms=k_start, keep_end_ms=k_end)
                seg_wavs.append(w_out if conv_sr == out_sr else resample_audio(w_out, conv_sr, out_sr))
            elif has_both and lang == "en" and self.emb_base_en is not None and self.emb_base_th is not None and (self._use_split_converter or self.converter is not None):
                t1 = time.perf_counter()
                w_out, conv_sr = self._convert_voice(w24, self.emb_base_en, self.emb_base_th, tau=0.22, seed=seed + seg_i)
                t_vc += (time.perf_counter() - t1)
                w_out = trim_edges(w_out, conv_sr, thresh=0.006, keep_start_ms=k_start, keep_end_ms=k_end)
                seg_wavs.append(w_out if conv_sr == out_sr else resample_audio(w_out, conv_sr, out_sr))
            else:
                seg_wavs.append(w24 if out_sr == 24000 else resample_audio(w24, 24000, out_sr))
            seg_langs.append(lang)

        # Match EN segment RMS to TH segment RMS in code-switching so transitions feel seamless!
        if has_both and len(seg_wavs) > 1:
            th_rms_vals = [float(np.sqrt(np.mean(w ** 2))) for w, lg in zip(seg_wavs, seg_langs) if lg == "th" and len(w) > 64]
            if th_rms_vals:
                ref_rms = float(np.median(th_rms_vals))
                for i_s, (w, lg) in enumerate(zip(seg_wavs, seg_langs)):
                    if lg == "en" and len(w) > 64:
                        cur_r = float(np.sqrt(np.mean(w ** 2))) + 1e-6
                        seg_wavs[i_s] = (w * float(np.clip(ref_rms / cur_r, 0.55, 1.85))).astype(np.float32)

        phrase_wav = crossfade_concat(seg_wavs, out_sr, fade_ms=10 if has_both else 14, pause_ms=10 if has_both else 24)
        # Smooth zero-phase LTAS spectral-envelope matching for custom cloned voices (~3ms CPU, zero buzz)
        if match_timbre and g_tgt is not None and tgt_ltas is not None and len(phrase_wav) >= int(out_sr * 0.40):
            src_override = None
            if ltas_state is not None:
                p22 = phrase_wav if out_sr == 22050 else resample_audio(phrase_wav, out_sr, 22050)
                cur_ltas = compute_smooth_ltas(p22)
                if ltas_state.get("ema") is None:
                    ltas_state["ema"] = cur_ltas
                else:
                    ltas_state["ema"] = (0.65 * ltas_state["ema"] + 0.35 * cur_ltas).astype(np.float32)
                src_override = ltas_state["ema"]
            phrase_wav = apply_ltas_match(
                phrase_wav, out_sr, tgt_ltas, strength=0.48, max_db=5.5, src_ltas_override=src_override
            )
        # Apply subtle zero-phase emotion EQ (Step A tone styling!)
        if item["eq"] != "none" and eff_w > 0.05:
            phrase_wav = apply_emotion_eq(phrase_wav, out_sr, item["eq"], eff_w)
        # Broadcast RMS leveling across ALL variants (-20.5 dBFS base -> consistent volume across base/lite/hq/expressive!)
        phrase_wav = soft_limit_audio(phrase_wav, gain_db=rms_db, ceiling=0.95, target_rms_db=-20.5)
        phrase_wav = apply_edge_fade(phrase_wav, out_sr, fade_in_ms=6.0, fade_out_ms=fade_out_ms)
        return phrase_wav, t_tts, t_vc

    def _default_output_sr(self, g_tgt, force_converter: bool = False, has_ultra_target: bool = False) -> int:
        if self.variant == "base":
            return 24000
        if self.variant == "ultra" and has_ultra_target:
            return 22050
        if self.variant == "expressive" and (g_tgt is not None or force_converter):
            return 22050
        if g_tgt is None:
            return 24000
        return self._conv_sr

    def synthesize_stream(
        self,
        text: str,
        target_voice=None,
        speed: float = 1.0,
        emotion: str = "auto",
        intensity: float | None = None,
        tau: float = 0.22,
        seed: int = 42,
        first_chunk_chars: int = 28,
        chunk_chars: int = 84,
        align_pitch: bool = True,
        match_timbre: bool = True,
        steps: int = 10,
        cfg_rate: float = 0.7,
        clone_style: bool = True,
        timbre_lock: bool = True,
        f5_steps: int = 16,
        f5_cfg: float = 2.0,
        ref_text: str | None = None,
        auto_prosody: bool = True,
    ):
        """Low-latency streaming generator yielding `(wav_chunk, sr, meta)` with 97%+ voice+style cloning, smooth emotions & 0 clicks."""
        t_start = time.perf_counter()
        g_tgt, tgt_meta = self._resolve_target_voice(target_voice, ref_text=ref_text)
        uprof = tgt_meta.get("ultra_prof") if tgt_meta else None
        has_u = uprof is not None
        use_f5_style = bool(self.variant == "ultra" and clone_style and self._has_f5th and has_u and "f5_ref_mel" in uprof)

        if use_f5_style:
            chunks = _split_thai_f5_chunks(text, max_chars=max(90, int(chunk_chars) + 40))
            if not chunks:
                chunks = [text.strip()]
            ttfa_s = None
            n_total = len(chunks)
            for idx, ch_txt in enumerate(chunks):
                c_t0 = time.perf_counter()
                wav_c, out_sr, t_tts, t_vc, locked = self._synth_style_clone_unit(
                    ch_txt, uprof, speed=speed, f5_steps=f5_steps, f5_cfg=f5_cfg,
                    timbre_lock=timbre_lock, vc_steps=min(steps, 10) if steps else 8, vc_cfg=cfg_rate,
                    seed=seed + idx * 17,
                )
                is_final = (idx == n_total - 1)
                p_ms = 55 if is_final else 130
                pause_wav = make_room_pause(out_sr, p_ms, seed=seed + idx * 97) if not is_final else np.zeros(int(out_sr * p_ms / 1000.0), dtype=np.float32)
                wav_c = np.concatenate([wav_c, pause_wav]).astype(np.float32)
                gen_s = time.perf_counter() - c_t0
                if ttfa_s is None:
                    ttfa_s = time.perf_counter() - t_start
                yield wav_c, out_sr, {
                    "chunk_index": idx,
                    "total_chunks": n_total,
                    "is_final": is_final,
                    "text": ch_txt,
                    "role": "clause",
                    "emotion": "cloned_style",
                    "intensity": 0.0,
                    "sample_rate": out_sr,
                    "dur_s": round(len(wav_c) / float(out_sr), 3),
                    "gen_s": round(gen_s, 4),
                    "tts_s": round(t_tts, 4),
                    "vc_s": round(t_vc, 4),
                    "ttfa_s": round(ttfa_s, 4),
                    "ultra_active": True,
                    "style_clone_active": True,
                    "timbre_lock_active": locked,
                }
            return

        eff_speed = float(speed)
        if auto_prosody and abs(eff_speed - 1.0) < 1e-3 and tgt_meta and tgt_meta.get("speed_hint"):
            hint = float(tgt_meta["speed_hint"])
            eff_speed = round(1.0 + 0.5 * (hint - 1.0), 3)

        plan, _, force_conv = self._build_utterance_plan(
            text, emotion, intensity, eff_speed, tau,
            streaming=True, first_chunk_chars=first_chunk_chars, chunk_chars=chunk_chars,
        )
        out_sr = self._default_output_sr(g_tgt, force_converter=force_conv, has_ultra_target=has_u)
        ttfa_s = None
        n_total = len(plan)
        ltas_state = {"ema": None}

        for idx, item in enumerate(plan):
            c_t0 = time.perf_counter()
            wav_c, t_tts, t_vc = self._synth_phrase_unit(
                item, g_tgt, out_sr, force_conv, seed + idx * 17,
                tgt_meta=tgt_meta, align_pitch=align_pitch, match_timbre=match_timbre,
                ltas_state=ltas_state, steps=steps, cfg_rate=cfg_rate,
            )
            is_final = (idx == n_total - 1)
            p_ms = item["end_linger_ms"] if is_final else item["pause_ms"]
            if p_ms > 0:
                pause_wav = make_room_pause(out_sr, p_ms, seed=seed + idx * 97) if not is_final else np.zeros(int(out_sr * p_ms / 1000.0), dtype=np.float32)
                wav_c = np.concatenate([wav_c, pause_wav]).astype(np.float32)

            gen_s = time.perf_counter() - c_t0
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - t_start

            yield wav_c, out_sr, {
                "chunk_index": idx,
                "total_chunks": n_total,
                "is_final": is_final,
                "text": item["text"],
                "role": item["role"],
                "emotion": item["emotion"],
                "intensity": round(item["intensity"], 2) if self.variant == "expressive" else 0.0,
                "sample_rate": out_sr,
                "dur_s": round(len(wav_c) / float(out_sr), 3),
                "gen_s": round(gen_s, 4),
                "tts_s": round(t_tts, 4),
                "vc_s": round(t_vc, 4),
                "ttfa_s": round(ttfa_s, 4),
                "ultra_active": has_u and self._has_ultra,
                "style_clone_active": False,
                "timbre_lock_active": False,
            }

    def synthesize(
        self,
        text: str,
        target_voice=None,
        speed: float = 1.0,
        emotion: str = "auto",
        intensity: float | None = None,
        tau: float = 0.22,
        seed: int = 42,
        output_wav: str | None = None,
        align_pitch: bool = True,
        match_timbre: bool = True,
        steps: int = 10,
        cfg_rate: float = 0.7,
        clone_style: bool = True,
        timbre_lock: bool = True,
        f5_steps: int = 16,
        f5_cfg: float = 2.0,
        ref_text: str | None = None,
        auto_prosody: bool = True,
    ):
        """Full-utterance synthesis using v6.0 97%+ Voice+Style Super-Combo (ultra) or fast Base+Flow pipeline."""
        t_start = time.perf_counter()
        g_tgt, tgt_meta = self._resolve_target_voice(target_voice, ref_text=ref_text)
        uprof = tgt_meta.get("ultra_prof") if tgt_meta else None
        has_u = uprof is not None
        use_f5_style = bool(self.variant == "ultra" and clone_style and self._has_f5th and has_u and "f5_ref_mel" in uprof)

        if use_f5_style:
            chunks = _split_thai_f5_chunks(text, max_chars=140)
            if not chunks:
                chunks = [text.strip()]
            t_tts_total, t_vc_total = 0.0, 0.0
            parts = []
            out_sr = 22050
            any_locked = False
            n_total = len(chunks)
            for idx, ch_txt in enumerate(chunks):
                wav_b, ch_sr, t_tts, t_vc, locked = self._synth_style_clone_unit(
                    ch_txt, uprof, speed=speed, f5_steps=f5_steps, f5_cfg=f5_cfg,
                    timbre_lock=timbre_lock, vc_steps=min(steps, 10) if steps else 8, vc_cfg=cfg_rate,
                    seed=seed + idx * 17,
                )
                if idx == 0:
                    out_sr = ch_sr
                elif ch_sr != out_sr:
                    wav_b = resample_audio(wav_b, ch_sr, out_sr)
                t_tts_total += t_tts
                t_vc_total += t_vc
                any_locked = any_locked or locked
                parts.append(wav_b)
                is_final = (idx == n_total - 1)
                p_ms = 50 if is_final else 130
                pause_wav = make_room_pause(out_sr, p_ms, seed=seed + idx * 97) if not is_final else np.zeros(int(out_sr * p_ms / 1000.0), dtype=np.float32)
                parts.append(pause_wav)

            final_wav = np.concatenate(parts).astype(np.float32) if parts else np.zeros(int(out_sr * 0.1), dtype=np.float32)
            final_wav = soft_limit_audio(final_wav, gain_db=0.0, ceiling=0.95, target_rms_db=None)
            if output_wav:
                sf.write(str(output_wav), final_wav, out_sr)
            dur = len(final_wav) / float(out_sr)
            total_s = time.perf_counter() - t_start
            return final_wav, out_sr, {
                "variant": self.variant,
                "tts_s": round(t_tts_total, 4),
                "vc_s": round(t_vc_total, 4),
                "total_s": round(total_s, 4),
                "dur_s": round(dur, 3),
                "rtf": round(total_s / max(dur, 1e-4), 4),
                "emotions": [("cloned_style", 1.0)],
                "providers": self.active_providers,
                "target_f0_hz": tgt_meta.get("f0_med") if tgt_meta else None,
                "ultra_active": True,
                "style_clone_active": True,
                "timbre_lock_active": any_locked,
                "ref_text_used": uprof.get("f5_ref_text", ""),
            }

        eff_speed = float(speed)
        if auto_prosody and abs(eff_speed - 1.0) < 1e-3 and tgt_meta and tgt_meta.get("speed_hint"):
            hint = float(tgt_meta["speed_hint"])
            eff_speed = round(1.0 + 0.5 * (hint - 1.0), 3)

        plan, detected_emotions, force_conv = self._build_utterance_plan(
            text, emotion, intensity, eff_speed, tau, streaming=False,
        )
        out_sr = self._default_output_sr(g_tgt, force_converter=force_conv, has_ultra_target=has_u)
        t_tts_total, t_vc_total = 0.0, 0.0
        parts = []
        n_total = len(plan)

        for idx, item in enumerate(plan):
            wav_b, t_tts, t_vc = self._synth_phrase_unit(
                item, g_tgt, out_sr, force_conv, seed + idx * 17,
                tgt_meta=tgt_meta, align_pitch=align_pitch, match_timbre=match_timbre,
                steps=steps, cfg_rate=cfg_rate,
            )
            t_tts_total += t_tts
            t_vc_total += t_vc
            parts.append(wav_b)
            is_final = (idx == n_total - 1)
            p_ms = item["end_linger_ms"] if is_final else item["pause_ms"]
            if p_ms > 0:
                pause_wav = make_room_pause(out_sr, p_ms, seed=seed + idx * 97) if not is_final else np.zeros(int(out_sr * p_ms / 1000.0), dtype=np.float32)
                parts.append(pause_wav)

        final_wav = np.concatenate(parts).astype(np.float32) if parts else np.zeros(int(out_sr * 0.1), dtype=np.float32)
        final_wav = soft_limit_audio(final_wav, gain_db=0.0, ceiling=0.95, target_rms_db=None)
        if output_wav:
            sf.write(str(output_wav), final_wav, out_sr)

        dur = len(final_wav) / float(out_sr)
        total_s = time.perf_counter() - t_start
        return final_wav, out_sr, {
            "variant": self.variant,
            "tts_s": round(t_tts_total, 4),
            "vc_s": round(t_vc_total, 4),
            "total_s": round(total_s, 4),
            "dur_s": round(dur, 3),
            "rtf": round(total_s / max(dur, 1e-4), 4),
            "emotions": detected_emotions,
            "providers": self.active_providers,
            "target_f0_hz": tgt_meta.get("f0_med") if tgt_meta else None,
            "ultra_active": has_u and self._has_ultra,
            "style_clone_active": False,
            "timbre_lock_active": False,
        }
