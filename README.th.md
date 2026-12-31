<p align="center">
  <img src="./assets/banner.jpg" alt="ThaiVoice 4.2 — สังเคราะห์เสียงไทย-อังกฤษ อารมณ์ไหลลื่น และโคลนเสียง" width="100%" />
</p>

# ThaiVoice-Lite (v6.0)

**[English](./README.md)** | **ภาษาไทย (Thai)**

> ระบบสังเคราะห์เสียงพูดสองภาษา **ไทย + อังกฤษ (Bilingual TTS)**, **โคลนทั้งเนื้อเสียง + วิธีพูดเหมือนต้นฉบับ 97%+** (Pure-ONNX `F5-TTS-THAI` + `Vocos-24kHz` + `Whisper-TH Auto-ASR` + `Seed-VC Ultra Timbre Lock`), **ใส่อารมณ์อัตโนมัติอย่างไหลลื่น** และ **สตรีมเสียงเรียลไทม์** บน **ONNX Runtime** (CPU, CUDA, CoreML, DirectML, NNAPI — ไร้ PyTorch และไร้ `espeak-ng`)

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-Tatsuyato%2FThaiVoice--Lite-blue)](https://huggingface.co/Tatsuyato/ThaiVoice-Lite)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Live%20Demo-ThaiVoice--Lite--Demo-indigo)](https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo)
[![Web Studio](https://img.shields.io/badge/Web%20Studio-thaivoice--studio-green)](https://github.com/Tatsuyato/thaivoice-studio)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](./LICENSE)

---

## ลิงก์หลักและเอกสารทั้งหมด
- **คลังไฟล์โมเดล (Hugging Face):** [`https://huggingface.co/Tatsuyato/ThaiVoice-Lite`](https://huggingface.co/Tatsuyato/ThaiVoice-Lite) (ขนาดรวมทั้งหมดเพียง `~110.74 MB`)
- **ทดลองเล่นออนไลน์ (HF Space):** [`https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo`](https://huggingface.co/spaces/Tatsuyato/ThaiVoice-Lite-Demo)
- **เว็บสตูดิโอแบบรันเอง (FastAPI + Web Audio Streaming):** [`https://github.com/Tatsuyato/thaivoice-studio`](https://github.com/Tatsuyato/thaivoice-studio)
- **เอกสารคู่มือแบบละเอียด:**
  - **ภาษาไทย:** [เอกสารอ้างอิง API และพารามิเตอร์ทั้งหมด](./docs/th/API_REFERENCE.md) · [คู่มือการใช้งานและการปรับแต่งเชิงลึก](./docs/th/GUIDE.md)
  - **English:** [API & Parameter Reference](./docs/en/API_REFERENCE.md) · [Usage & Deployment Guide](./docs/en/GUIDE.md)

---

## จุดเด่นหลักในเวอร์ชัน v6.0
1. **โหมดโคลนทั้ง "เนื้อเสียง + วิธีพูด/จังหวะ" เหมือนต้นฉบับ 97%+ (`variant="ultra"`, อัปเกรดใหญ่ใน v6.0):**
   - **Pure-ONNX Super-Combo (ไร้ PyTorch 100%)** ผสาน 2 เครื่องยนต์เข้าด้วยกันอย่างไร้รอยต่อ:
     - **`F5-TTS-THAI` DiT FP16 (`634.8 MB`, `cos=1.000000`) + `Vocos-24kHz` FP16 (`25.8 MB`, `cos=0.999996`) + `Whisper-TH` INT8 Auto-ASR (`models/f5th/*`):** โคลน **วิธีพูด จังหวะเว้นวรรค ลมหายใจ น้ำเสียงการแสดง และวรรณยุกต์ไทยครบ 5 เสียง** จากคลิปต้นฉบับโดยตรง (ไร้กลิ่น Paradee 100%) พร้อม **Smart VAD Pause-Boundary Clipping** (ตัดคลิปอ้างอิงตรงช่องเงียบ ไม่ตัดกลางคำ) และถอดข้อความต้นฉบับอัตโนมัติเก็บลง `.npz` ให้ครั้งเดียว
     - **`Seed-VC Ultra` Timbre Lock (`models/ultra/*`, `533.8 MB`) + Hybrid `Kokoro EN`:** ล็อกเนื้อเสียงให้เหมือนคนจริง **`96.4%–98.0%+`** (`WavLM 96–98%`, `CAM++ 94–99%`, `OpenVoice-SE 98–99%`) ครอบคลุมทั้งดราม่า, ข่าว, วรรณยุกต์ 5 เสียง, คลิปสั้นมาก (2 วินาที) และ **สลับอ่านคำภาษาอังกฤษแท้** ในเสียงเดียวกันเป๊ะ
   - **ไร้ PyTorch, ไร้ `transformers`, ไร้ `torchaudio`, ไร้ `librosa`** — รันด้วย NumPy/SciPy + ONNX Runtime ล้วน 100% ปรับ `clone_style`, `timbre_lock`, `ref_text` ได้อิสระ
2. **อัปเกรดการโคลนเสียงรุ่นเบาสำหรับมือถือ + Layer 1 Auto-Prosody (`lite` / `hq`, `110.74 MB`):**
   - **Auto-Prosody (`auto_prosody=True`, เพิ่มขนาด 0 MB):** ปรับความเร็วและจังหวะพูดของโหมดเบา (`lite`, `hq`, `expressive`) ให้ใกล้เคียงคนต้นแบบอัตโนมัติ
   - **Auto-VAD + Multi-Window Profiling:** ตัดช่วงเงียบและเสียงรบกวนพื้นหลังอัตโนมัติก่อนสกัดเอกลักษณ์เสียง ช่วยให้คลิปดิบที่มีเสียงเงียบปนเยอะโคลนได้ดีขึ้นมหาศาล (คะแนนความเหมือนเสียง GE2E พุ่ง `+0.20`)
   - **Adaptive Vocal-Tract & F0 Alignment:** ปรับสมดุลช่องเสียง (Formant `0.85–0.98`) และระดับเสียงอัตโนมัติเมื่อโคลนเสียงชายทุ้มเข้ม โดยยังคง **รูปคลื่นวรรณยุกต์ไทยครบ 5 เสียง 100%** (ได้คะแนนความเหมือนเสียง GE2E `0.804–0.815` สูงกว่า OpenVoiceV2 ต้นฉบับ)
   - **Smooth Zero-Phase LTAS Timbre Matching (~3 ms บน CPU ไร้เสียงซ่า):** ปรับสมดุลความอุ่น/ทุ้มของเนื้อเสียงให้ตรงกับต้นแบบ (ลดความเพี้ยนโทนเสียงจาก `7.05 dB` เหลือ `2.2 dB`) พร้อมรองรับการบันทึกโปรไฟล์แบบ `.npz` (`~3 KB`) และใช้งานร่วมกับ `.npy` เดิมได้ 100%
2. **สถาปัตยกรรม Shared Studio Vocoder (เบาลง 30% เหลือทั้งคลัง `110.74 MB`):**
   - แยกไฟล์โมเดลเป็น **INT8 Flow / Emotion Adapter ขนาดเล็ก** + **Shared Studio HiFi-GAN (`vocoder_studio_fp16.onnx`, `29.03 MB`)**
   - โหมด `lite` และ `expressive` **แชร์ Vocoder ตัวเดียวใน RAM ร่วมกัน** และ `lite` กับ `hq` **แชร์ Flow ตัวเดียวกัน** ช่วยประหยัดทั้งพื้นที่และหน่วยความจำ
2. **เสียงโคลนเหมือนคนจริง คงวรรณยุกต์ไทยครบ 5 เสียง:**
   - ใช้การแปลงเนื้อเสียงแบบ Pitch-Preserving ทำให้คำไทย 5 วรรณยุกต์ไม่เพี้ยน (`มา ม่า ม้า หมา`, `เสือ เสื่อ เสื้อ`) โคลนได้จากคลิปเสียงอ้างอิงเพียง 3–10 วินาที และบันทึกเป็นโปรไฟล์ `.npy` ขนาดแค่ `~1 KB` ไว้ใช้ซ้ำได้ทันที
3. **อ่านไทย + อังกฤษ + ไทยปนอังกฤษ (Code-Switching) โดยไม่ต้องลง `espeak-ng`:**
   - มี `FastThaiG2P` ที่กรองเครื่องหมาย `!`/`?`/`...` ออกก่อนแปลงเสียง (ไม่มีเสียงแถม `"เออ/เวอ"`)
   - มีพจนานุกรมอังกฤษ `125,000` คำ พร้อมระบบแยก **CamelCase** (`ThaiVoice`, `FastAPI`), แยกคำประสม (`runtime` → `run` + `time`), กฎ **Silent-E** และเชื่อมความดังเสียงไทย↔อังกฤษให้เนียนเป็นประโยคเดียวกัน
4. **ระบบเสียงตามอารมณ์ไหลลื่น (Smooth Expressive v4.2 — 6 อารมณ์ + อัตโนมัติ):**
   - รองรับ `auto`, `neutral`, `happy`, `sad`, `angry`, `surprised`, `warm`
   - **Emotion Momentum** เกลี่ยการเปลี่ยนอารมณ์ข้ามประโยคและจำกัดการกระโดดของความเร็ว/ความดังไม่ให้อารมณ์ตัดกัน, **Unified Acoustic Path** ป้องกันโทนไมค์สลับไปมาระหว่างประโยคปกติกับอารมณ์, แถบ `intensity` ไล่ระดับจริง `0.0 → 1.0`, ดักคำปฏิเสธ (`ไม่ได้ดีใจ`) และแยกช่วงอารมณ์ในประโยคไทยยาวๆ (`แต่`)
5. **สตรีมเสียงสดไร้เสียงคลิก (`synthesize_stream`):**
   - ส่งเสียงออกทีละช่วงทันที (`max_click = 0.00000`), ใช้ตัววางแผนประโยคเดียวกับ `synthesize()` และมีตัวช่วยแปลงเป็น `PCM16` / `streaming WAV` พร้อมใช้งาน
6. **จัดการ CPU Threads อัตโนมัติ + รองรับ GPU/NPU (`device="auto"`):**
   - `num_threads="auto"` และ `device="auto"` เร่งความเร็ว `vocoder_studio_fp16.onnx` (~85% ของงานคำนวณ) บน `CUDA`, `CoreML`, `DirectML` หรือ `NNAPI` อัตโนมัติเมื่อเครื่องมี GPU/NPU และสลับกลับ CPU อัตโนมัติเมื่อเป็นเครื่อง CPU ล้วน

---

## เปรียบเทียบโหมดโมเดล (`variant`)

ไฟล์น้ำหนักโมเดลทั้งหมดเก็บอยู่บน **[`Tatsuyato/ThaiVoice-Lite`](https://huggingface.co/Tatsuyato/ThaiVoice-Lite)** (ดาวน์โหลดอัตโนมัติผ่าน `huggingface_hub`)

| `variant` | โครงสร้างภายใน | ขนาดใช้งาน (TH+EN) | Sample Rate | เหมาะกับงานแบบไหน |
| :--- | :--- | :---: | :---: | :--- |
| `"base"` | Paradee TH + Kokoro EN (`base_tts_*_int8.onnx`) | `20.0 MB` | `24,000 Hz` | เสียงผู้ช่วย AI พื้นฐาน เร็วที่สุด (ไม่โคลนเสียง) |
| `"lite"` | Shared `flow_lite_int8` + Shared `vocoder_studio_fp16` | `69.4 MB` | `22,050 Hz` | โคลนเสียงเหมือนคนจริง น้ำหนักเบา เร็วบน CPU/GPU/มือถือ (แนะนำ) |
| `"hq"` | Shared `flow_lite_int8` + Thai-Soup `vocoder_hq_int8` | `63.0 MB` | `22,050 Hz` | โคลนเสียงคมชัดระดับสตูดิโอด้วยตัวถอดรหัส Thai-Soup INT8 |
| `"expressive"` | `flow_expressive_int8` + Shared `vocoder_studio_fp16` + `emotion_router_int8` | `69.8 MB` | `22,050 Hz` | อ่านนิยาย/แชทบอท/พากย์เสียงที่ต้องการ 6 อารมณ์ + Auto-Emotion + โคลนเสียง |
| `"ultra"` | Pure-ONNX `F5-TTS-THAI` + `Vocos-24kHz` + `Whisper-TH Auto-ASR` + `Seed-VC Ultra` Timbre Lock | `+534 MB` (`ultra`) + `+954 MB` (`f5th`) | `22,050 / 24,000 Hz` | **โคลนทั้งเนื้อเสียงและวิธีพูดเหมือนจริง 97%+ (ไทย + อังกฤษ + จังหวะพูด)** (แนะนำ GPU, รัน CPU ได้) |

---

## การติดตั้ง

### แบบ CPU ล้วน (ค่าเริ่มต้น — รองรับ Linux, macOS, Windows, Docker, มือถือ)
```bash
pip install -r requirements.txt
```

### แบบเร่งความเร็วด้วยการ์ดจอ NVIDIA GPU (ทางเลือก — Vocoder เร็วขึ้น 5–15 เท่า)
```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
pip install numpy scipy soundfile huggingface_hub pythainlp \
  https://github.com/awslabs/FastThaiG2P/archive/refs/heads/main.zip
```

> **หมายเหตุ:** บน Ubuntu/Debian ต้องติดตั้ง `libsndfile1` (`sudo apt-get install -y libsndfile1`) และไม่ต้องติดตั้ง PyTorch หรือ `espeak-ng` แต่อย่างใด

---

## เริ่มต้นใช้งานอย่างรวดเร็ว (Quickstart)

```python
from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile

# ดาวน์โหลดโมเดลจาก Hugging Face ครั้งแรกครั้งเดียว (~110.7 MB)
model_dir = snapshot_download("Tatsuyato/ThaiVoice-Lite")

# 1. โคลนเสียงเหมือนคนจริง (โหมด lite)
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

# 2. เสียงตามอารมณ์อัตโนมัติแบบสตรีมสด (โหมด expressive)
exp = ThaiVoiceMobile(model_dir, variant="expressive", num_threads="auto", device="auto")
for chunk_wav, sr, meta in exp.synthesize_stream(
    text="เย้! สำเร็จแล้ว ดีใจจังเลย! เมื่อวานเกือบจะท้อแล้วนะ... ขอบคุณทุกคนมากนะคะ Thank you so much!",
    target_voice=f"{model_dir}/voice_profiles/thai_male.npy",
    emotion="auto",
):
    print(f"chunk={meta['chunk_index']} emotion={meta['emotion']}({meta['intensity']}) ttfa={meta['ttfa_s']}s")
```

---

## สรุปพารามิเตอร์ทั้งหมดที่ใส่ได้

ดูรายละเอียดครบทุกเมธอด ค่าที่ส่งกลับ โปรไฟล์เสียงเริ่มต้น และข้อควรระวังได้ที่ **[เอกสารอ้างอิง API ภาษาไทย](./docs/th/API_REFERENCE.md)**

| พารามิเตอร์ | ใช้ที่เมธอด | ค่าที่รองรับ | ค่าเริ่มต้น | คำอธิบาย |
| :--- | :--- | :--- | :---: | :--- |
| `variant` | `__init__` | `"ultra"`, `"lite"`, `"hq"`, `"expressive"`, `"base"` | `"lite"` | โหมดโมเดลที่ต้องการใช้งาน (`"ultra"` = โคลนเหมือนจริง 97%+) |
| `num_threads` | `__init__` | `"auto"` หรือเลขจำนวนเต็ม `>= 1` | `"auto"` | จำนวนเธรด CPU (`"auto"` = `min(4, max(2, cores // 2))`) |
| `device` | `__init__` | `"auto"`, `"cpu"`, `"cuda"`, `"coreml"`, `"dml"`, `"nnapi"` | `"auto"` | อุปกรณ์ประมวลผล (สลับกลับ CPU อัตโนมัติเมื่อไม่มี GPU) |
| `target_voice` | `synthesize*` | `None`, ไฟล์ `.npy`, ไฟล์เสียง (`.wav/.mp3/.flac/.ogg` 3–10 วิ), `np.ndarray` | `None` | เสียงต้นแบบสำหรับโคลนเสียง |
| `speed` | `synthesize*` | `float` (`0.60 – 1.40`) | `1.0` | ความเร็วการพูดพื้นฐาน |
| `emotion` | `synthesize*` | `"auto"`, `"neutral"`, `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"warm"` | `"auto"` | อารมณ์เสียง (เฉพาะโหมด `expressive`) |
| `intensity` | `synthesize*` | `None` (อัตโนมัติ) หรือ `float` (`0.0 – 1.0`) | `None` | ความเข้มข้นอารมณ์แบบไล่ระดับต่อเนื่อง |
| `tau` | `synthesize*` | `float` (`0.0 – 0.8`) | `0.3` | ความยืดหยุ่น/ความหลากหลายของเนื้อเสียงโคลน |
| `seed` | `synthesize*` | `int` | `42` | ค่าสุ่มเริ่มต้นเพื่อให้สร้างเสียงซ้ำได้ใกล้เคียงเดิม |
| `first_chunk_chars` | `synthesize_stream` | `int >= 12` | `28` | ความยาวสูงสุดของท่อนแรกตอนสตรีม (ยิ่งน้อย ยิ่งเริ่มพูดไว) |
| `chunk_chars` | `synthesize_stream` | `int >= 24` | `84` | ความยาวสูงสุดของท่อนถัดไปตอนสตรีม |
| `clone_style` | `synthesize*` | `bool` | `True` | เปิดโคลนวิธีพูด/จังหวะพูดจากต้นฉบับด้วย `F5-TTS-THAI` Pure-ONNX (`variant="ultra"`) |
| `timbre_lock` | `synthesize*` | `bool` | `True` | เปิดล็อกเนื้อเสียง 97%+ ด้วย `Seed-VC Ultra` ทับบน `F5-TTS-THAI` + `Kokoro EN` |
| `ref_text` | `synthesize*` / `extract_ultra_profile` | `None` หรือ `str` | `None` | ข้อความของเสียงต้นแบบ (ถ้าไม่ใส่ `Whisper-TH` ONNX จะถอดให้อัตโนมัติและแคชใน `.npz`) |
| `f5_steps` / `f5_cfg` | `synthesize*` | `int` (`8–32`) / `float` (`0–4`) | `16` / `2.0` | จำนวนรอบ ODE และค่า CFG ของ `F5-TTS-THAI` |
| `auto_prosody` | `synthesize*` | `bool` | `True` | เปิด Layer 1 ปรับจังหวะการพูดอัตโนมัติในโหมดเบา (`lite`/`hq`/`expressive`) |

---

## สคริปต์ตัวอย่างพร้อมรัน (`examples/`)
- [`examples/01_basic_tts.py`](./examples/01_basic_tts.py) — สังเคราะห์เสียงไทย / อังกฤษ / ไทยปนอังกฤษ
- [`examples/02_voice_cloning.py`](./examples/02_voice_cloning.py) — สกัดโปรไฟล์เสียง `.npy` ขนาด 1 KB และโคลนเสียง
- [`examples/03_expressive_emotions.py`](./examples/03_expressive_emotions.py) — ทดสอบครบ 6 อารมณ์, Auto-Emotion และไล่ระดับ `intensity`
- [`examples/04_streaming_audio.py`](./examples/04_streaming_audio.py) — สตรีมเสียงสดทีละช่วงพร้อมแปลง PCM16 และ Streaming WAV Header
- [`examples/05_cpu_gpu_benchmark.py`](./examples/05_cpu_gpu_benchmark.py) — วัดความเร็ว RTF, TTFA และเช็กอุปกรณ์ที่รันจริง (`cpu` vs `auto`)

---

## ลิขสิทธิ์และเครดิต
- เผยแพร่ภายใต้ลิขสิทธิ์ **Apache-2.0** ([LICENSE](./LICENSE))
- พัฒนาต่อยอดจาก MakHamTTS Paradee 1.1, Kokoro-82M English, OpenVoiceV2 Tone Color Converter, VISTEC ThaiSER และ AWS Labs `FastThaiG2P`
