<p align="center">
  <img src="./assets/banner.jpg" alt="ThaiVoice 4.2 — Lightweight Thai + English TTS, Expressive Emotions & Voice Cloning" width="100%" />
</p>

# ThaiVoice-Lite (v6.0)

**English** | **[ภาษาไทย (Thai)](./README.th.md)**

> Lightweight, zero-PyTorch, zero-espeak **Bilingual (Thai + English) Text-to-Speech**, **97%+ Voice + Speaking Style Cloning** (Pure-ONNX `F5-TTS-THAI` + `Vocos-24kHz` + `Whisper-TH Auto-ASR` + `Seed-VC Ultra Timbre Lock`), **Smooth Expressive Auto-Emotion**, and **Low-Latency Streaming** powered by **ONNX Runtime** (CPU, CUDA, CoreML, DirectML, NNAPI).

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-Tatsuyato%2FThaiVoice--Lite-blue)](https://huggingface.co/Tatsuyato/ThaiVoice-Lite)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Live%20Demo-ThaiVoice--Lite--Demo-indigo)](https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo)
[![Web Studio](https://img.shields.io/badge/Web%20Studio-thaivoice--studio-green)](https://github.com/Tatsuyato/thaivoice-studio)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](./LICENSE)

---

## Links & Ecosystem
- **Model Weights (Hugging Face):** [`https://huggingface.co/Tatsuyato/ThaiVoice-Lite`](https://huggingface.co/Tatsuyato/ThaiVoice-Lite) (`~110.74 MB` total for all 4 tiers)
- **Live Interactive Demo (HF Space):** [`https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo`](https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo)
- **Self-Hosted Web App (FastAPI + Web Audio Streaming):** [`https://github.com/Tatsuyato/thaivoice-studio`](https://github.com/Tatsuyato/thaivoice-studio)
- **Detailed Documentation:**
  - **English:** [API & Parameter Reference](./docs/en/API_REFERENCE.md) · [Usage & Deployment Guide](./docs/en/GUIDE.md)
  - **ภาษาไทย:** [เอกสารอ้างอิง API และพารามิเตอร์ทั้งหมด](./docs/th/API_REFERENCE.md) · [คู่มือการใช้งานและการปรับแต่ง](./docs/th/GUIDE.md)

---

## Key Features (v6.0)
1. **97%+ Human-Level Voice + Speaking Style Cloning (`variant="ultra"`, Upgraded in v6.0):**
   - **Pure Zero-PyTorch ONNX Runtime Super-Combo** combining:
     - **`F5-TTS-THAI` DiT FP16 (`634.8 MB`, `cos=1.000000`) + `Vocos-24kHz` FP16 (`25.8 MB`, `cos=0.999996`) + `Whisper-TH` INT8 Auto-ASR (`models/f5th/*`):** Clones the reference speaker's **exact speaking style, rhythm, pauses, breath, Thai dub cadence, and all 5 Thai lexical tones** — zero Paradee cadence, zero manual `ref_text` needed (auto-transcribed ONCE and cached inside `.npz`), plus **Smart VAD Pause-Boundary Clipping** (never cuts mid-word, zero ref bleed-over)!
     - **`Seed-VC Ultra` Timbre Lock (`models/ultra/*`, `533.8 MB`) + Hybrid `Kokoro EN`:** Locks voice timbre to **`96.4%–98.0%+` human-normalized similarity** (`WavLM 96–98%`, `CAM++ 94–99%`, `OpenVoice-SE 98–99%`) across Thai drama, news, 5-tones, short 2s clips, AND **native English code-switching** inside the exact same cloned voice!
   - **Zero-PyTorch, Zero-`transformers`, Zero-`torchaudio`, Zero-`librosa`** — 100% pure NumPy/SciPy + ONNX Runtime, with optional `clone_style=True/False`, `timbre_lock=True/False`, and `ref_text="..."`.
2. **Fast Mobile High-Fidelity Voice Cloning + Layer 1 Auto-Prosody (`lite` / `hq`, `110.74 MB`):**
   - **Reference Auto-Prosody (`auto_prosody=True`, 0 MB overhead):** Automatically matches the reference speaker's natural speaking cadence on fast mobile tiers (`lite`, `hq`, `expressive`).
   - **Adaptive Auto-VAD + Multi-Window Profiling:** Automatically strips silent gaps and room hum before encoding and stabilizes longer clips (`+0.20` unbiased GE2E similarity jump on noisy/silent uploads!).
   - **Adaptive Vocal-Tract & F0 Alignment:** Smoothly aligns formant ratios (`0.85–0.98`) and F0 via optional `praat-parselmouth` when cloning deep male/baritone voices from the female base speaker — keeping **100% of Thai 5-tone contours intact** while beating original PyTorch OpenVoiceV2 (`GE2E 0.804–0.815` vs `0.790`).
   - **Smooth Zero-Phase LTAS Timbre Matching (~3 ms CPU, zero buzz):** Aligns voiced spectral warmth/resonance (`LTAS error 7.05 dB → 2.2 dB`), with `.npz` acoustic profile persistence (`~3 KB`) and full `.npy` backward compatibility.
2. **Modular Shared Studio Vocoder (`110.74 MB` total repo, -30% smaller than v4.1):**
   - Decoupled into lightweight **INT8 Flow / Emotion Adapter** + **Shared Studio HiFi-GAN (`vocoder_studio_fp16.onnx`, `29.03 MB`)**.
   - `lite` and `expressive` share **1 single Studio Vocoder in RAM**, and `lite` and `hq` share **1 single Flow in RAM** via process-wide session caching.
2. **Human-Quality Voice Cloning with 5-Tone Thai Preservation:**
   - Pitch-preserving voice conversion keeps all 5 Thai lexical tones intact (`มา ม่า ม้า หมา`, `เสือ เสื่อ เสื้อ`) while transferring speaker timbre from any 3–10 second audio clip (`1 KB` reusable `.npy` voice profile).
3. **Bilingual Thai + English + Code-Switching (Zero `espeak-ng`):**
   - Built-in `FastThaiG2P` (with punctuation sanitization so `!`/`?` never produce phantom syllables) + `125,000`-word `ZeroEspeakEnglishG2P` with **CamelCase splitting** (`ThaiVoice`, `FastAPI`), **compound splitting** (`runtime` → `run` + `time`), **Silent-E rules**, and RMS-matched Thai↔English stitching.
4. **Smooth Neural Expressive Auto-Emotion (6 Emotions):**
   - Supports `auto`, `neutral`, `happy`, `sad`, `angry`, `surprised`, and `warm`.
   - **Smooth Emotion Momentum** blends transitions and clamps speed/RMS jumps across sentences, **Unified Acoustic Path** prevents microphone-tone switching between neutral and emotional lines, **monotonic `intensity` (`0.0 → 1.0`)**, negation guard (`ไม่ได้ดีใจ` / `not happy`), and contrast splitting for long Thai paragraphs.
5. **Zero-Click Low-Latency Streaming (`synthesize_stream`):**
   - Streams audio chunk-by-chunk with `0.00000` boundary clicks, unified utterance planning (`synthesize()` and `synthesize_stream()` match), and helpers for raw PCM16 / streaming WAV.
6. **Smart CPU Threading & Auto GPU/NPU Acceleration:**
   - `num_threads="auto"` and `device="auto"` automatically accelerate the FP16 Studio Vocoder (~85% of compute) on `CUDA`, `CoreML`, `DirectML`, or `NNAPI` when available, with automatic fallback to `CPUExecutionProvider`.

---

## Model Tiers (`variant`) & Footprint

All model weights are hosted at **[`Tatsuyato/ThaiVoice-Lite`](https://huggingface.co/Tatsuyato/ThaiVoice-Lite)** (downloaded automatically via `huggingface_hub`).

| `variant` | Architecture | Bilingual Size | Sample Rate | Best For |
| :--- | :--- | :---: | :---: | :--- |
| `"base"` | Paradee TH + Kokoro EN (`base_tts_*_int8.onnx`) | `20.0 MB` | `24,000 Hz` | Fastest Siri-like base voice (no cloning) |
| `"lite"` | Shared `flow_lite_int8` + Shared `vocoder_studio_fp16` | `69.4 MB` | `22,050 Hz` | Default human-quality cloning, fast CPU/GPU/mobile |
| `"hq"` | Shared `flow_lite_int8` + Thai-Soup `vocoder_hq_int8` | `63.0 MB` | `22,050 Hz` | Studio-grade cloning with INT8 Thai-Soup decoder |
| `"expressive"` | `flow_expressive_int8` + Shared `vocoder_studio_fp16` + `emotion_router_int8` | `69.8 MB` | `22,050 Hz` | Auto-Emotion / 6 emotions + voice cloning + streaming |
| `"ultra"` | Pure-ONNX `F5-TTS-THAI` + `Vocos-24kHz` + `Whisper-TH Auto-ASR` + `Seed-VC Ultra` Timbre Lock | `+534 MB` (`ultra`) + `+954 MB` (`f5th`) | `22,050 / 24,000 Hz` | **97%+ Voice + Speaking Style Cloning (Timbre + Cadence + Pauses + TH/EN)** (GPU recommended, CPU supported) |

---

## Installation

### CPU-Only (Recommended Default — Linux, macOS, Windows, Docker, Mobile)
```bash
pip install -r requirements.txt
```

### With NVIDIA GPU Acceleration (Optional — 5–15× Faster Vocoder)
```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
pip install numpy scipy soundfile huggingface_hub pythainlp \
  https://github.com/awslabs/FastThaiG2P/archive/refs/heads/main.zip
```

> **Note:** `libsndfile` is required by `soundfile` (included on macOS/Windows wheels; on Ubuntu/Debian run `sudo apt-get install -y libsndfile1`). Zero PyTorch and zero `espeak-ng` are required.

---

## Quickstart

```python
from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile

# Download weights once from Hugging Face (~110.7 MB total)
model_dir = snapshot_download("Tatsuyato/ThaiVoice-Lite")

# 1. Human-Quality Voice Cloning (Lite)
tts = ThaiVoiceMobile(model_dir, variant="lite", num_threads="auto", device="auto")
wav, sr, stats = tts.synthesize(
    text="สวัสดีครับ วันนี้ใช้ Google Colab รัน ONNX Runtime บน CPU สำเร็จแล้วครับ",
    target_voice=f"{model_dir}/voice_profiles/thai_male.npy",
    speed=1.0,
    tau=0.22,
    seed=42,
    output_wav="output_lite.wav",
)
print(stats)

# 2. Smooth Expressive Auto-Emotion + Real-Time Streaming
exp = ThaiVoiceMobile(model_dir, variant="expressive", num_threads="auto", device="auto")
for chunk_wav, sr, meta in exp.synthesize_stream(
    text="เย้! สำเร็จแล้ว ดีใจจังเลย! เมื่อวานเกือบจะท้อแล้วนะ... ขอบคุณทุกคนมากนะคะ Thank you so much!",
    target_voice=f"{model_dir}/voice_profiles/thai_male.npy",
    emotion="auto",
):
    print(f"chunk={meta['chunk_index']} emotion={meta['emotion']}({meta['intensity']}) ttfa={meta['ttfa_s']}s")
```

---

## Parameters Quick Summary

See full documentation of every method, return field, and preset in **[English API Reference](./docs/en/API_REFERENCE.md)** or **[เอกสารอ้างอิงภาษาไทย](./docs/th/API_REFERENCE.md)**.

| Parameter | Where | Allowed Values | Default | Summary |
| :--- | :--- | :--- | :---: | :--- |
| `variant` | `__init__` | `"ultra"`, `"lite"`, `"hq"`, `"expressive"`, `"base"` | `"lite"` | Model tier (`"ultra"` = 97%+ Pure-ONNX cloning) |
| `num_threads` | `__init__` | `"auto"` or `int >= 1` | `"auto"` | CPU threads (`min(4, max(2, cores // 2))`) |
| `device` | `__init__` | `"auto"`, `"cpu"`, `"cuda"`, `"coreml"`, `"dml"`, `"nnapi"` | `"auto"` | Hardware accelerator (auto-fallback to CPU) |
| `target_voice` | `synthesize*` | `None`, `.npy`, `.wav/.mp3/.flac/.ogg` (3–10s), `np.ndarray` | `None` | Target speaker for voice cloning |
| `speed` | `synthesize*` | `float` (`0.60 – 1.40`) | `1.0` | Base speech rate multiplier |
| `emotion` | `synthesize*` | `"auto"`, `"neutral"`, `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"warm"` | `"auto"` | Emotion mode (`expressive` only) |
| `intensity` | `synthesize*` | `None` (auto) or `float` (`0.0 – 1.0`) | `None` | Smooth emotional strength |
| `tau` | `synthesize*` | `float` (`0.0 – 0.8`) | `0.3` | Timbre sampling variance |
| `seed` | `synthesize*` | `int` | `42` | Reproducibility seed |
| `first_chunk_chars` | `synthesize_stream` | `int >= 12` | `28` | Max length of first streaming chunk (controls TTFA) |
| `chunk_chars` | `synthesize_stream` | `int >= 24` | `84` | Max length of subsequent streaming chunks |
| `clone_style` | `synthesize*` | `bool` | `True` | Use Pure-ONNX `F5-TTS-THAI` native speaking style cloning on `variant="ultra"` |
| `timbre_lock` | `synthesize*` | `bool` | `True` | Apply Pure-ONNX `Seed-VC Ultra` timbre lock over `F5-TTS-THAI` + `Kokoro EN` |
| `ref_text` | `synthesize*` / `extract_ultra_profile` | `None` or `str` | `None` | Optional reference transcript (if `None`, Pure-ONNX `Whisper-TH` auto-transcribes & caches in `.npz`) |
| `f5_steps` / `f5_cfg` | `synthesize*` | `int` (`8–32`) / `float` (`0–4`) | `16` / `2.0` | `F5-TTS-THAI` EPSS+Sway flow-matching steps & CFG strength |
| `auto_prosody` | `synthesize*` | `bool` | `True` | Layer 1 reference speaking-rate matching on fast mobile tiers (`lite`/`hq`/`expressive`) |

---

## Runnable Examples
- [`examples/01_basic_tts.py`](./examples/01_basic_tts.py) — Base & Lite Thai / English / Code-Switching TTS
- [`examples/02_voice_cloning.py`](./examples/02_voice_cloning.py) — Extract reusable 1 KB `.npy` voice profile & clone
- [`examples/03_expressive_emotions.py`](./examples/03_expressive_emotions.py) — All 6 emotions, Auto-Emotion & `intensity` sweep
- [`examples/04_streaming_audio.py`](./examples/04_streaming_audio.py) — Real-time chunk streaming (PCM16 + streaming WAV header)
- [`examples/05_cpu_gpu_benchmark.py`](./examples/05_cpu_gpu_benchmark.py) — Benchmark RTF, TTFA & active providers (`cpu` vs `auto`)

---

## License & Credits
- Licensed under **Apache-2.0** ([LICENSE](./LICENSE)).
- Built upon MakHamTTS Paradee 1.1, Kokoro-82M English, OpenVoiceV2 Tone Color Converter, VISTEC ThaiSER, and AWS Labs `FastThaiG2P`.
