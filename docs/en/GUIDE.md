# Usage, Tuning & Deployment Guide (English)

**English** | **[ภาษาไทย](../th/GUIDE.md)** | **[API Reference](./API_REFERENCE.md)**

Practical engineering guide for getting the best audio quality, fastest speed, and smoothest emotions out of **ThaiVoice-Lite v4.2**.

---

## 1. Choosing the Right Variant
- **Need maximum speed / lowest CPU load (no voice cloning)?** → Use `variant="base"` (`~0.08 RTF` on 2 CPU cores, `24 kHz`, Siri-like Paradee voice).
- **Need human-quality voice cloning on CPU, GPU, or mobile?** → Use `variant="lite"` (Shared `flow_lite_int8` + Shared `vocoder_studio_fp16`). Sounds completely human and accelerates 5–15× on GPU/NPU.
- **Want the Thai-Soup INT8 decoder for cloning?** → Use `variant="hq"` (shares `flow_lite_int8` with `lite`).
- **Need emotions / narration / chatbots / stories?** → Use `variant="expressive"` (shares `vocoder_studio_fp16` with `lite`, supports `auto` or 6 explicit emotions + voice cloning + zero-click streaming).

---

## 2. Writing Text for Natural Thai, English & Emotions

### Thai & Bilingual Code-Switching
- **Thai spacing:** Use natural Thai clause spaces where you want a gentle breath pause.
- **Punctuation (`!`, `?`, `...`):** Safe to use freely! In v4.2, punctuation drives emotion prediction and breath timing, and is cleanly stripped before `FastThaiG2P` so it is never spoken aloud.
- **English words & brands:** CamelCase (`ThaiVoice`, `FastAPI`, `PyTorch`), compounds (`ONNX Runtime`, `offline`), and acronyms (`CPU`, `GPU`, `AI`, `API`) are handled automatically without `espeak-ng`.
- **Numbers in Thai:** Writing Thai number words (`สามสิบสององศา`) gives the cleanest pronunciation in Thai sentences; digits inside English phrases (`20`, `30`) are expanded automatically.

### Expressive Emotion Tips
- **Auto-Emotion (`emotion="auto"`):**
  - Separate distinct emotional beats with `!`, `?`, `...`, newlines, or Thai contrast words (`แต่`, `ทว่า`).
  - v4.2 automatically smooths transitions (**Emotion Momentum**) and keeps a unified microphone tone across `neutral` and emotional sentences so changes feel natural instead of spliced.
- **Controlling Intensity (`intensity`):**
  - `0.2 – 0.4`: Subtle, conversational emotional color (great for assistants).
  - `0.6 – 0.8`: Clear expressive storytelling.
  - `0.85 – 1.0`: Full dramatic acting cadence.

---

## 3. Voice Cloning Best Practices
1. **Reference clip quality:** Record **3–10 seconds** of clean speech in a quiet room, close to the mic, with **no background music or heavy reverb**.
2. **Pre-extract once:** Call `engine.extract_voice_profile("my_voice.wav", save_path="my_voice.npy")` once. The resulting `.npy` file is only **~1 KB** and avoids re-running the Speaker Encoder on every sentence.
3. **Tuning `tau`:**
   - Start at `tau=0.25–0.30` (cleanest, closest to studio quality).
   - Lower to `tau=0.15–0.20` if you want extra-steady narration.

---

## 4. CPU vs GPU / Mobile Acceleration

### CPU Performance Tuning
- By default (`num_threads="auto"`), ThaiVoice chooses `min(4, max(2, cpu_count // 2))`.
- On dedicated 8-core laptops or smartphones, passing `num_threads=4` or `num_threads=6` typically achieves **`0.20 – 0.35 RTF`** (3–5× faster than real-time).
- Avoid setting `num_threads` higher than physical performance cores (oversubscribing threads can slow down small ONNX Conv1d ops).

### GPU / NPU Acceleration (`device="auto"`)
- In v4.2, the heaviest module (**`vocoder_studio_fp16.onnx`**, ~85% of runtime) is pure FP16/FP32 and automatically runs on:
  - **NVIDIA CUDA:** Install `onnxruntime-gpu` (`device="auto"` or `"cuda"`).
  - **Apple Silicon (macOS/iOS):** Install `onnxruntime-silicon` / CoreML EP (`device="auto"` or `"coreml"`).
  - **Windows DirectML:** Install `onnxruntime-directml` (`device="auto"` or `"dml"`).
  - **Android NNAPI:** Use ONNX Runtime Mobile with NNAPI EP (`device="nnapi"`).
- If no accelerator is installed, `device="auto"` silently falls back to `CPUExecutionProvider`.

---

## 5. Real-Time Streaming Integration
- Use `engine.synthesize_stream(...)` to receive chunks immediately as each clause finishes.
- Lower `first_chunk_chars` (e.g., `20–28`) for faster **Time-To-First-Audio (TTFA)**; keep `chunk_chars=84` for smooth body chunks.
- Every yielded `wav_chunk` is raised-cosine edge-faded to exact `0.0` at both ends (`max_click = 0.00000`).
- For HTTP streaming WAV responses: yield `make_streaming_wav_header(sr)` once, then yield `pcm16_bytes(wav_chunk)` for every chunk.

---

## 6. Troubleshooting
- **`libsndfile` / MP3 error on Linux:** Install `sudo apt-get install -y libsndfile1` (>= 1.1 for MP3/OGG/FLAC support) or convert reference audio to `.wav`.
- **Offline deployment:** Download `Tatsuyato/ThaiVoice-Lite` once via `snapshot_download("Tatsuyato/ThaiVoice-Lite", local_dir="./thaivoice_models")`, pass `model_dir="./thaivoice_models"`, and set `HF_HUB_OFFLINE=1` — zero internet required at runtime.
- **Switching between `lite` and `expressive` RAM usage:** Keep both instances in the same process with the same `num_threads` and `device` so they automatically share 1 single `vocoder_studio_fp16.onnx` session in RAM.
