# API & Parameter Reference (English)

**English** | **[ภาษาไทย](../th/API_REFERENCE.md)** | **[Back to README](../../README.md)**

Complete reference for `ThaiVoiceMobile` (v5.0), every configurable parameter, valid value range, return schema, built-in voice presets, helper utilities, and environment variables.

---

## 1. `ThaiVoiceMobile(...)` — Engine Initialization

```python
from thaivoice_mobile import ThaiVoiceMobile

engine = ThaiVoiceMobile(
    model_dir: str,
    variant: str = "lite",
    converter_variant: str | None = None,
    num_threads: int | str = "auto",
    device: str = "auto",
)
```

### Parameters
| Parameter | Type | Allowed Values | Default | Details |
| :--- | :--- | :--- | :---: | :--- |
| `model_dir` | `str \| Path` | Path to local `Tatsuyato/ThaiVoice-Lite` snapshot | *required* | Must contain `models/` (or model files directly) and `voice_profiles/`. |
| `variant` | `str` | `"ultra"`, `"lite"`, `"hq"`, `"expressive"`, `"base"` | `"lite"` | Selects the pipeline tier: <br>• `"ultra"`: Pure-ONNX In-Context DiT (`models/ultra/*`, Seed-VC Whisper-Small + Weight-Only FP16 CFM + BigVGAN-v2) — **97%+ human-level voice cloning**.<br>• `"base"`: Direct 24 kHz Paradee TH + Kokoro EN (no cloning, fastest).<br>• `"lite"`: Shared `flow_lite_int8` + Shared `vocoder_studio_fp16` (human quality, fast CPU/GPU).<br>• `"hq"`: Shared `flow_lite_int8` + `vocoder_hq_int8` (Thai-Soup INT8 Studio HiFi-GAN).<br>• `"expressive"`: `flow_expressive_int8` + Shared `vocoder_studio_fp16` + `emotion_router_int8`. |
| `converter_variant` | `str \| None` | `None`, `"lite"`, `"hq"` | `None` | Optional legacy override when `variant` is `"lite"` or `"hq"`. Usually leave as `None`. |
| `num_threads` | `int \| str` | `"auto"` or integer `>= 1` | `"auto"` | ONNX Runtime CPU intra-op thread count. `"auto"` evaluates to `max(2, min(4, cpu_count // 2))` on 4+ core machines and `cpu_count` on 1–3 core machines. |
| `device` | `str` | `"auto"`, `"cpu"`, `"cuda"`, `"coreml"`, `"dml"`, `"nnapi"` | `"auto"` | Target execution provider:<br>• `"auto"`: Accelerates FP16 Studio Vocoder on first available GPU/NPU (`CUDA` → `CoreML` → `DirectML` → `NNAPI`) and falls back to `CPUExecutionProvider` automatically; keeps INT8 Flow/TTS on CPU for maximum stability.<br>• `"cpu"`: Forces pure `CPUExecutionProvider` on every subgraph.<br>• `"cuda"` / `"coreml"` / `"dml"` / `"nnapi"`: Requests that specific provider (with automatic fallback to CPU if unavailable). |

### Properties
- **`engine.active_providers` (`dict`):**
  ```python
  {
      "cpu_pipeline": ["CPUExecutionProvider"],
      "vocoder": ["CUDAExecutionProvider", "CPUExecutionProvider"],  # or CPU
      "num_threads": 4,
      "shared_vocoder": True,
      "vocal_tract_align": True,   # True when praat-parselmouth is installed
  }
  ```

> **RAM Sharing:** Multiple `ThaiVoiceMobile` instances inside the same Python process automatically share cached ONNX sessions (`base_tts_th`, `base_tts_en`, `speaker_encoder`, `flow_lite_int8`, `vocoder_studio_fp16`) keyed by `(model_path, num_threads, providers)`.

---

## 2. `engine.synthesize(...)` — Full-Utterance Synthesis

```python
wav, sr, stats = engine.synthesize(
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
)
```

### Parameters
| Parameter | Type | Allowed Values / Range | Default | Details |
| :--- | :--- | :--- | :---: | :--- |
| `text` | `str` | Any Thai, English, or mixed Thai+English text | *required* | Supports Thai 5 tones, English CamelCase (`ThaiVoice`), tech acronyms (`ONNX Runtime`, `API`, `CPU`), numbers, and punctuation (`!`, `?`, `...` guide emotion/pauses without being spoken aloud). |
| `target_voice` | `None \| str \| Path \| np.ndarray` | `None`, `.npz` / `.npy` file path, audio file path (`.wav`, `.mp3`, `.flac`, `.ogg`, 3–30s), or `(1, 256, 1)` `float32` array | `None` | Target speaker timbre. `None` uses the default Paradee female voice. Audio files & `.npz` profiles enable full v4.3 vocal-tract & LTAS timbre alignment. Ignored when `variant="base"`. |
| `speed` | `float` | `0.60 – 1.40` (internally clamped `0.68–1.36` TH, `0.76–1.26` EN) | `1.0` | Base speech rate multiplier (`< 1.0` slower, `> 1.0` faster). Combines smoothly with emotion pace when `variant="expressive"`. |
| `emotion` | `str` | `"auto"`, `"neutral"`, `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"warm"` | `"auto"` | Active only when `variant="expressive"`:<br>• `"auto"`: Predicts emotion per sentence/clause via `emotion_router_int8` with negation guard & context carry-over.<br>• Explicit emotion name: Forces that emotion across the text. |
| `intensity` | `float \| None` | `None` or `0.0 – 1.0` | `None` | Active only when `variant="expressive"`. `None` uses router-predicted intensity (or `0.85` for explicit emotions, `0.0` for `"neutral"`). Smooth monotonic curve (`intensity ** 0.85`) scaling speed, pauses, tone EQ, RMS, and neural emotion adapter. |
| `tau` | `float` | `0.0 – 0.8` | `0.22` | Latent flow noise temperature during voice conversion. Lower (`0.18–0.25`) = cleaner/tighter speaker lock; higher (`0.35–0.50`) = richer variance. |
| `seed` | `int` | Any integer | `42` | Random seed for deterministic voice conversion noise & room-tone pauses. |
| `output_wav` | `str \| Path \| None` | Output `.wav` file path or `None` | `None` | If provided, writes 32-bit float WAV directly to disk via `soundfile.write`. |
| `align_pitch` | `bool` | `True`, `False` | `True` | Enables v4.3 adaptive vocal-tract & pitch alignment (via optional `praat-parselmouth`) for lower-pitched target voices (`< 175 Hz`). Preserves 100% Thai 5-tone contours. |
| `match_timbre` | `bool` | `True`, `False` | `True` | Enables v4.3 smooth zero-phase LTAS spectral-envelope matching (~3 ms CPU, zero buzz) when cloning from audio files or `.npz` profiles. |
| `steps` | `int` | `4 – 30` (recommended `10`) | `10` | Active only when `variant="ultra"`: ODE diffusion steps for In-Context CFM (`10` already achieves `97%–101%` human-normalized similarity). |
| `cfg_rate` | `float` | `0.0 – 1.5` | `0.7` | Active only when `variant="ultra"`: Classifier-Free Guidance scale for speaker timbre adherence (`0.7` recommended). |

### Return Value: `(wav, sr, stats)`
- **`wav`** (`np.ndarray`, `float32`, 1D mono in `[-0.95, 0.95]`): Broadcast-leveled (`-20.5 dBFS` target, `0.00%` clipping) waveform.
- **`sr`** (`int`): Sample rate — `24000` Hz for uncloned base voice, `22050` Hz for cloned/expressive audio.
- **`stats`** (`dict`):
  ```python
  {
      "variant": "expressive",
      "tts_s": 0.2412,        # Base TTS time (seconds)
      "vc_s": 4.9120,         # Voice Conversion / Vocoder time (seconds)
      "total_s": 5.2104,      # Total wall-clock time (seconds)
      "dur_s": 5.184,         # Generated audio duration (seconds)
      "rtf": 1.0051,          # Real-Time Factor (total_s / dur_s; < 1.0 = faster than real-time)
      "emotions": [           # Populated for variant="expressive"
          {"sentence": "เย้! สอบผ่านแล้ว!", "emotion": "happy", "intensity": 0.84}
      ],
      "providers": { ... },   # Same dict as engine.active_providers
  }
  ```

---

## 3. `engine.synthesize_stream(...)` — Real-Time Streaming Generator

```python
for wav_chunk, sr, meta in engine.synthesize_stream(
    text: str,
    target_voice=None,
    speed: float = 1.0,
    emotion: str = "auto",
    intensity: float | None = None,
    tau: float = 0.3,
    seed: int = 42,
    first_chunk_chars: int = 28,
    chunk_chars: int = 84,
):
    ...
```

### Additional Streaming Parameters
| Parameter | Type | Allowed Values | Default | Details |
| :--- | :--- | :--- | :---: | :--- |
| `first_chunk_chars` | `int` | `>= 12` (recommended `20–40`) | `28` | Soft character limit for the very first chunk to minimize **TTFA (Time-To-First-Audio)**. |
| `chunk_chars` | `int` | `>= 24` (recommended `60–100`) | `84` | Soft character limit for subsequent chunks (`lite` / `hq` / `base`). |

### Yielded Tuple: `(wav_chunk, sr, meta)`
- **`wav_chunk`** (`np.ndarray`, `float32`, 1D mono): Edge-faded chunk (`wav_chunk[0] == 0.0`, `wav_chunk[-1] == 0.0` → guaranteed `0.00000` click when concatenated!).
- **`sr`** (`int`): Constant across every chunk in the stream (`22050` or `24000`).
- **`meta`** (`dict`):
  | Key | Type | Meaning |
  | :--- | :--- | :--- |
  | `chunk_index` | `int` | 0-based chunk index |
  | `total_chunks` | `int` | Total number of chunks planned for this utterance |
  | `is_final` | `bool` | `True` on the last chunk |
  | `text` | `str` | Exact text synthesized in this chunk |
  | `role` | `str` | `"hook"` (opening emotional phrase), `"body"`, or `"tail"` (closing phrase) |
  | `emotion` | `str \| None` | Active emotion name (`None` for non-expressive variants) |
  | `intensity` | `float` | Effective emotional intensity (`0.0 – 1.0`) |
  | `sample_rate` | `int` | Chunk sample rate in Hz |
  | `dur_s` | `float` | Audio duration of this chunk in seconds |
  | `gen_s` | `float` | Wall-clock synthesis time for this chunk in seconds |
  | `tts_s` / `vc_s` | `float` | TTS and VC/Vocoder breakdown for this chunk |
  | `ttfa_s` | `float` | Time-To-First-Audio from `synthesize_stream()` call until chunk 0 was yielded |

### Streaming Helpers
- **`pcm16_bytes(wav: np.ndarray) -> bytes`**: Converts `float32` waveform `[-1, 1]` to little-endian signed 16-bit PCM bytes (`<i2`).
- **`make_streaming_wav_header(sr: int, channels: int = 1, bits_per_sample: int = 16) -> bytes`**: Returns a 44-byte streaming RIFF/WAVE header (`0xFFFFFFFF` unbounded size) for HTTP `audio/wav` chunked responses.

---

## 4. `engine.extract_voice_profile(...)` — Extract Voice Profile (`.npz` / `.npy`)

```python
emb = engine.extract_voice_profile(
    wav_path_or_array,          # str | Path | np.ndarray
    sr: int | None = None,      # required only if passing np.ndarray
    save_path: str | None = None,   # ".npz" (~3 KB, recommended) or ".npy" (~1 KB)
    use_vad: bool = True,       # auto-strips silent gaps & room hum
    return_metadata: bool = False,
)
```
- **Returns:** `np.ndarray` `(1, 256, 1)` `float32` (or `(emb, meta)` when `return_metadata=True`).
- **Tip:** Save as `.npz` (`~3 KB`) to persist the speaker embedding **plus** target F0 median and smooth LTAS timbre signature for full v4.3 cloning fidelity across sessions (`.npy` remains 100% backward-compatible).

---

## 5. `engine.predict_emotion(text: str)` — Auto-Emotion Classifier

```python
emotion, intensity, prob_map = engine.predict_emotion("เย้! สอบผ่านแล้ว ดีใจสุดๆ!")
# -> ("happy", 0.84, {"neutral": 0.02, "happy": 0.91, "sad": 0.01, ...})
```
- Active when `variant="expressive"` (returns `("neutral", 0.0, {"neutral": 1.0})` for other variants).
- Includes built-in **Negation Guard** (e.g., `"ไม่ได้ดีใจเลยนะ"`, `"not happy"` suppresses false-positive `happy`).

---

## 6. Built-In Preset Voice Profiles (`voice_profiles/`)

| File | Display Profile | Character |
| :--- | :--- | :--- |
| `None` | Base Paradee | Crisp Siri-like Thai female (`24 kHz`) |
| `voice_profiles/thai_male.npy` | Thai Male | Clear, natural Thai male narrator |
| `voice_profiles/thai_female.npy` | Thai Female | Soft, smooth Thai female |
| `voice_profiles/porjai_1.npy` | Porjai 1 | Expressive Thai female (lower-mid tone) |
| `voice_profiles/porjai_2.npy` | Porjai 2 | Clear young Thai male |
| `voice_profiles/porjai_3.npy` | Porjai 3 | Bright, lively Thai female |
| `voice_profiles/porjai_4.npy` | Porjai 4 | Warm Thai female |

> *(Internal files `base_paradee.npy` and `base_en.npy` are source embeddings used internally for voice conversion — do not pass them as target presets.)*

---

## 7. Environment Variables (for `thaivoice-studio` Web Server)

| Variable | Default | Allowed Values | Description |
| :--- | :---: | :--- | :--- |
| `MODEL_ID` | `Tatsuyato/ThaiVoice-Lite` | Hugging Face repo ID | Source model repository |
| `THREADS` | `2` | `"auto"` or `int >= 1` | CPU thread count for ONNX Runtime |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `coreml`, `dml`, `nnapi` | ONNX Runtime execution provider |
| `DATA_DIR` | `./data` | Directory path | Runtime cache (`hf/`, `voices/`, `outputs/`) |
| `PORT` | `8000` | `int` | HTTP server port |
| `MAX_TEXT_CHARS` | `1000` | `int >= 1` | Maximum input text length per request |
| `MAX_UPLOAD_MB` | `25` | `int >= 1` | Maximum reference audio upload size |
| `MODEL_CHECK_INTERVAL` | `3600` | `int >= 60` | Auto-update check interval (seconds) |
| `HF_HUB_OFFLINE` | `0` | `0` or `1` | Set `1` for strictly offline mode |
