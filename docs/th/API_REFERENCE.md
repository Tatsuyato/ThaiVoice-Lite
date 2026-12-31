# เอกสารอ้างอิง API และพารามิเตอร์ทั้งหมด (ภาษาไทย)

**[English](../en/API_REFERENCE.md)** | **ภาษาไทย** | **[กลับหน้า README](../../README.th.md)**

คู่มืออ้างอิงฉบับเต็มสำหรับ `ThaiVoiceMobile` (v5.0) ระบุทุกพารามิเตอร์ ค่าที่รองรับ ค่าเริ่มต้น โครงสร้างข้อมูลที่ส่งกลับ รายชื่อโปรไฟล์เสียงเริ่มต้น ฟังก์ชันเสริม และตัวแปรสภาพแวดล้อม

---

## 1. `ThaiVoiceMobile(...)` — การสร้างและโหลดเอนจิน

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

### พารามิเตอร์
| พารามิเตอร์ | ชนิดข้อมูล | ค่าที่รองรับ | ค่าเริ่มต้น | รายละเอียด |
| :--- | :--- | :--- | :---: | :--- |
| `model_dir` | `str \| Path` | พาธโฟลเดอร์โมเดลที่โหลดจาก `Tatsuyato/ThaiVoice-Lite` | *จำเป็น* | ต้องมีโฟลเดอร์ `models/` และ `voice_profiles/` |
| `variant` | `str` | `"ultra"`, `"lite"`, `"hq"`, `"expressive"`, `"base"` | `"lite"` | เลือกระดับโมเดล:<br>• `"ultra"`: Pure-ONNX In-Context DiT (`models/ultra/*`) — **โคลนเสียงเหมือนจริงระดับ 97%+**<br>• `"base"`: เสียงพื้นฐาน Paradee 24 kHz + Kokoro EN (ไม่โคลนเสียง เร็วที่สุด)<br>• `"lite"`: Shared `flow_lite_int8` + Shared `vocoder_studio_fp16` (เสียงคนจริง น้ำหนักเบา เร็วบน CPU/GPU)<br>• `"hq"`: Shared `flow_lite_int8` + `vocoder_hq_int8` (Thai-Soup INT8 Studio HiFi-GAN)<br>• `"expressive"`: `flow_expressive_int8` + Shared `vocoder_studio_fp16` + `emotion_router_int8` (อารมณ์อัตโนมัติ / 6 อารมณ์) |
| `converter_variant` | `str \| None` | `None`, `"lite"`, `"hq"` | `None` | พารามิเตอร์เก่าสำหรับบังคับเลือกตัวแปลงเสียง (ปกติเว้นไว้เป็น `None`) |
| `num_threads` | `int \| str` | `"auto"` หรือเลขจำนวนเต็ม `>= 1` | `"auto"` | จำนวน CPU intra-op threads สำหรับ ONNX Runtime โดย `"auto"` จะเลือก `max(2, min(4, cpu_count // 2))` เพื่อความเร็วที่สมดุลโดยไม่กิน CPU เต็ม 100% |
| `device` | `str` | `"auto"`, `"cpu"`, `"cuda"`, `"coreml"`, `"dml"`, `"nnapi"` | `"auto"` | ตัวเร่งความเร็วฮาร์ดแวร์:<br>• `"auto"`: ส่ง `vocoder_studio_fp16` (~85% ของงานคำนวณ) ไปรันบน GPU/NPU ตัวแรกที่มี (`CUDA` → `CoreML` → `DirectML` → `NNAPI`) และตกมาใช้ CPU อัตโนมัติเมื่อไม่มี GPU<br>• `"cpu"`: บังคับใช้ `CPUExecutionProvider` ทุกส่วน<br>• `"cuda"` / `"coreml"` / `"dml"` / `"nnapi"`: ระบุตัวเร่งความเร็วเจาะจง (หากเครื่องไม่รองรับจะสลับกลับ CPU ให้อัตโนมัติไม่ error) |

### พร็อพเพอร์ตี้ตรวจสอบสถานะ
- **`engine.active_providers` (`dict`):** แสดง provider ที่รันจริง, จำนวนเธรด และสถานะ Shared Vocoder
  ```python
  {
      "cpu_pipeline": ["CPUExecutionProvider"],
      "vocoder": ["CUDAExecutionProvider", "CPUExecutionProvider"],
      "num_threads": 4,
      "shared_vocoder": True,
      "vocal_tract_align": True,   # True เมื่อติดตั้ง praat-parselmouth
  }
  ```

> **การประหยัด RAM:** หากสร้าง `ThaiVoiceMobile` หลาย `variant` ในโปรเซสเดียวกัน (เช่น โหลดทั้ง `lite` และ `expressive`) เอนจินจะแชร์ ONNX session ของ `base_tts_*`, `speaker_encoder`, `flow_lite_int8` และ `vocoder_studio_fp16` ร่วมกันใน RAM โดยโหลดเพียง 1 ชุดเท่านั้น

---

## 2. `engine.synthesize(...)` — สังเคราะห์เสียงเต็มประโยค/ย่อหน้า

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

### พารามิเตอร์
| พารามิเตอร์ | ชนิดข้อมูล | ค่าที่รองรับ / ช่วงค่า | ค่าเริ่มต้น | รายละเอียด |
| :--- | :--- | :--- | :---: | :--- |
| `text` | `str` | ข้อความภาษาไทย, อังกฤษ หรือไทยปนอังกฤษ | *จำเป็น* | รองรับ 5 วรรณยุกต์ไทย, คำอังกฤษ CamelCase (`ThaiVoice`), คำย่อ/เทค (`ONNX Runtime`, `API`, `CPU`) และเครื่องหมาย `!`, `?`, `...` (ใช้เดาอารมณ์และเว้นวรรคโดยไม่ออกเสียงแถม) |
| `target_voice` | `None \| str \| Path \| np.ndarray` | `None`, พาธไฟล์ `.npz` / `.npy`, ไฟล์เสียง (`.wav`, `.mp3`, `.flac`, `.ogg` ยาว 3–30 วิ), หรืออาเรย์ `(1, 256, 1)` `float32` | `None` | เสียงปลายทางที่ต้องการโคลน หากส่งไฟล์เสียงหรือ `.npz` ระบบจะเปิดใช้ v4.3 Auto-VAD + Vocal-Tract & LTAS Timbre Matching อัตโนมัติ |
| `speed` | `float` | `0.60 – 1.40` (ล็อกปลอดภัยภายใน `0.68–1.36` ไทย, `0.76–1.26` อังกฤษ) | `1.0` | ตัวคูณความเร็วการพูด (`< 1.0` ช้าลง, `> 1.0` เร็วขึ้น) ในโหมด `expressive` จะคูณร่วมกับจังหวะของแต่ละอารมณ์ |
| `emotion` | `str` | `"auto"`, `"neutral"`, `"happy"`, `"sad"`, `"angry"`, `"surprised"`, `"warm"` | `"auto"` | ใช้เฉพาะเมื่อ `variant="expressive"`:<br>• `"auto"`: เดาอารมณ์ทีละประโยค/ช่วงอัตโนมัติ พร้อมระบบดักคำปฏิเสธ (`ไม่ได้ดีใจ`) และเกลี่ยอารมณ์ต่อเนื่องข้ามประโยค<br>• ระบุชื่ออารมณ์ตรงๆ: บังคับใช้อารมณ์นั้นตลอดข้อความ |
| `intensity` | `float \| None` | `None` หรือ `0.0 – 1.0` | `None` | ใช้เฉพาะ `variant="expressive"`: `None` ให้ระบบปรับอัตโนมัติ (หรือ `0.85` เมื่อเลือกอารมณ์เอง, `0.0` สำหรับ `neutral`) ไล่ระดับแบบต่อเนื่อง (`intensity ** 0.85`) ตั้งแต่ `0.0` (ปกติ) → `1.0` (เต็มอารมณ์) |
| `tau` | `float` | `0.0 – 0.8` | `0.22` | ค่าความยืดหยุ่นของเนื้อเสียงโคลน ค่าน้อย (`0.18–0.25`) ล็อกเนื้อเสียงแน่นและใส, ค่าสูง (`0.35–0.50`) มีความหลากหลายมากขึ้น |
| `seed` | `int` | เลขจำนวนเต็มใดๆ | `42` | ค่าสุ่มเริ่มต้นเพื่อให้สร้างเสียงซ้ำได้ใกล้เคียงเดิม |
| `output_wav` | `str \| Path \| None` | พาธไฟล์ `.wav` หรือ `None` | `None` | หากระบุ จะบันทึกไฟล์เสียง `.wav` ลงดิสก์ให้ทันที |
| `align_pitch` | `bool` | `True`, `False` | `True` | เปิดใช้ v4.3 Adaptive Vocal-Tract & F0 Alignment (ผ่าน `praat-parselmouth`) เมื่อโคลนเสียงชาย/เสียงทุ้ม (`< 175 Hz`) โดยคงวรรณยุกต์ไทยครบ 5 เสียง |
| `match_timbre` | `bool` | `True`, `False` | `True` | เปิดใช้ v4.3 Smooth Zero-Phase LTAS Spectral-Envelope Matching (~3 ms บน CPU ไร้เสียงซ่า) เมื่อโคลนจากไฟล์เสียงหรือ `.npz` |
| `steps` | `int` | `4 – 30` (แนะนำ `10`) | `10` | ใช้เฉพาะเมื่อ `variant="ultra"`: จำนวนรอบ ODE diffusion (`10` รอบก็ทำคะแนนความเหมือนเทียบคนจริงได้ `97%–101%`) |
| `cfg_rate` | `float` | `0.0 – 1.5` | `0.7` | ใช้เฉพาะเมื่อ `variant="ultra"`: ค่าน้ำหนัก Classifier-Free Guidance ยึดเนื้อเสียงต้นแบบ (แนะนำ `0.7`) |

### ค่าที่ส่งกลับ: `(wav, sr, stats)`
- **`wav`** (`np.ndarray`, `float32`, โมโน 1D อยู่ในช่วง `[-0.95, 0.95]`): คลื่นเสียงที่ปรับความดังมาตรฐาน Broadcast (`-20.5 dBFS`, ไร้เสียงแตก `clip = 0.00%`)
- **`sr`** (`int`): Sample Rate — `24000` Hz (เสียงฐานไม่โคลน) หรือ `22050` Hz (เสียงโคลน/เสียงอารมณ์)
- **`stats`** (`dict`):
  ```python
  {
      "variant": "expressive",
      "tts_s": 0.2412,        # เวลาที่ใช้ในขั้น Base TTS (วินาที)
      "vc_s": 4.9120,         # เวลาที่ใช้ในขั้นแปลงเสียง/Vocoder (วินาที)
      "total_s": 5.2104,      # เวลาประมวลผลรวมทั้งหมด (วินาที)
      "dur_s": 5.184,         # ความยาวไฟล์เสียงที่ได้ (วินาที)
      "rtf": 1.0051,          # Real-Time Factor (total_s / dur_s; ยิ่งน้อยยิ่งเร็ว, < 1.0 คือเร็วกว่าเวลาจริง)
      "emotions": [           # รายการอารมณ์ของแต่ละประโยค (เฉพาะ expressive)
          {"sentence": "เย้! สอบผ่านแล้ว!", "emotion": "happy", "intensity": 0.84}
      ],
      "providers": { ... },   # ข้อมูลอุปกรณ์และเธรดที่ใช้รันจริง
  }
  ```

---

## 3. `engine.synthesize_stream(...)` — สตรีมเสียงทีละช่วงแบบเรียลไทม์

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

### พารามิเตอร์เพิ่มเติมสำหรับการสตรีม
| พารามิเตอร์ | ชนิดข้อมูล | ค่าที่รองรับ | ค่าเริ่มต้น | รายละเอียด |
| :--- | :--- | :--- | :---: | :--- |
| `first_chunk_chars` | `int` | `>= 12` (แนะนำ `20–40`) | `28` | เพดานจำนวนตัวอักษรของท่อนแรก เพื่อลดเวลาเริ่มพูด (**TTFA**) ให้ไวที่สุด |
| `chunk_chars` | `int` | `>= 24` (แนะนำ `60–100`) | `84` | เพดานจำนวนตัวอักษรของท่อนถัดๆ ไป (ในโหมด `lite`/`hq`/`base`) |

### ค่าที่ `yield` ออกมาทีละท่อน: `(wav_chunk, sr, meta)`
- **`wav_chunk`** (`np.ndarray`, `float32`, โมโน 1D): เสียงแต่ละท่อนที่ผ่านการเฟดหัว-ท้ายให้เป็น `0.0` เป๊ะ (ต่อกันได้ไร้เสียงคลิก `max_click = 0.00000`)
- **`sr`** (`int`): ค่า Sample Rate คงที่ตลอดทั้งสตรีม (`22050` หรือ `24000`)
- **`meta`** (`dict`):
  | คีย์ | ชนิด | ความหมาย |
  | :--- | :--- | :--- |
  | `chunk_index` | `int` | ลำดับท่อน (เริ่มจาก `0`) |
  | `total_chunks` | `int` | จำนวนท่อนทั้งหมดของข้อความนี้ |
  | `is_final` | `bool` | `True` เมื่อเป็นท่อนสุดท้าย |
  | `text` | `str` | ข้อความของท่อนนี้ |
  | `role` | `str` | บทบาทจังหวะ: `"hook"` (วลีเปิด), `"body"` (เนื้อความ), `"tail"` (วลีปิด) |
  | `emotion` | `str \| None` | ชื่ออารมณ์ที่ใช้ (`None` หากไม่ใช่โหมด `expressive`) |
  | `intensity` | `float` | ความเข้มข้นอารมณ์ของท่อนนี้ (`0.0 – 1.0`) |
  | `sample_rate` | `int` | Sample Rate (Hz) |
  | `dur_s` | `float` | ความยาวเสียงของท่อนนี้ (วินาที) |
  | `gen_s` | `float` | เวลาที่ใช้สร้างท่อนนี้ (วินาที) |
  | `tts_s` / `vc_s` | `float` | เวลาแยกส่วน TTS และ VC/Vocoder |
  | `ttfa_s` | `float` | Time-To-First-Audio (เวลานับจากเริ่มเรียกจนได้เสียงท่อนแรก) |

### ฟังก์ชันเสริมสำหรับสตรีมเสียง
- **`pcm16_bytes(wav: np.ndarray) -> bytes`**: แปลงคลื่นเสียง `float32` เป็นไบต์ PCM 16-bit (`<i2`) สำหรับส่งผ่าน WebSocket / NDJSON / Audio Player
- **`make_streaming_wav_header(sr: int, channels: int = 1, bits_per_sample: int = 16) -> bytes`**: สร้าง WAV Header 44 ไบต์แบบไม่จำกัดความยาว สำหรับส่งสตรีม HTTP `audio/wav` ทันที

---

## 4. `engine.extract_voice_profile(...)` — สกัดโปรไฟล์เสียง (`.npz` / `.npy`)

```python
emb = engine.extract_voice_profile(
    wav_path_or_array,          # str | Path | np.ndarray
    sr: int | None = None,      # จำเป็นเฉพาะกรณีส่งเป็น np.ndarray
    save_path: str | None = None,   # ".npz" (~3 KB แนะนำ) หรือ ".npy" (~1 KB)
    use_vad: bool = True,       # ตัดช่วงเงียบและเสียงรบกวนพื้นหลังอัตโนมัติ
    return_metadata: bool = False,
)
```
- **ส่งกลับ:** `np.ndarray` รูปทรง `(1, 256, 1)` ชนิด `float32` (หรือ `(emb, meta)` เมื่อ `return_metadata=True`)
- **ข้อแนะนำ:** บันทึกเป็น `.npz` (`~3 KB`) เพื่อเก็บทั้งเวกเตอร์เสียง + ค่า F0 กลาง + ลายเซ็นโทนเสียง LTAS สำหรับการโคลนความเหมือนสูงใน v4.3 (ไฟล์ `.npy` เดิมยังใช้งานได้ 100%)

---

## 5. `engine.predict_emotion(text: str)` — ทายอารมณ์จากข้อความ

```python
emotion, intensity, prob_map = engine.predict_emotion("เย้! สอบผ่านแล้ว ดีใจสุดๆ!")
# -> ("happy", 0.84, {"neutral": 0.02, "happy": 0.91, "sad": 0.01, ...})
```
- ทำงานในโหมด `variant="expressive"` พร้อมตัวดักคำปฏิเสธ (`ไม่ได้ดีใจ`, `ไม่สนุก`, `not happy`) เพื่อป้องกันการทายผิดเป็น `happy`

---

## 6. รายชื่อโปรไฟล์เสียงเริ่มต้น (`voice_profiles/`)

| ไฟล์โปรไฟล์ | ชื่อเสียง | ลักษณะเสียง |
| :--- | :--- | :--- |
| `None` | Base Paradee | เสียงหญิงไทยชัดเรียบสไตล์ผู้ช่วย AI (`24 kHz`) |
| `voice_profiles/thai_male.npy` | Thai Male | เสียงชายไทยนุ่ม ชัดเจน เหมาะกับบรรยาย |
| `voice_profiles/thai_female.npy` | Thai Female | เสียงหญิงไทยนุ่มนวล เป็นธรรมชาติ |
| `voice_profiles/porjai_1.npy` | Porjai 1 | เสียงหญิงไทยโทนกลาง-ทุ้ม |
| `voice_profiles/porjai_2.npy` | Porjai 2 | เสียงชายไทยวัยรุ่น คมชัด |
| `voice_profiles/porjai_3.npy` | Porjai 3 | เสียงหญิงไทยใส สดใส |
| `voice_profiles/porjai_4.npy` | Porjai 4 | เสียงหญิงไทยโทนอบอุ่น |

> *(ไฟล์ `base_paradee.npy` และ `base_en.npy` เป็นเวกเตอร์ต้นทางที่ใช้ภายในระบบแปลงเสียง ไม่ควรส่งเป็น `target_voice`)*

---

## 7. ตัวแปรสภาพแวดล้อม (สำหรับเว็บเซิร์ฟเวอร์ `thaivoice-studio`)

| ตัวแปร | ค่าเริ่มต้น | ค่าที่ใส่ได้ | คำอธิบาย |
| :--- | :---: | :--- | :--- |
| `MODEL_ID` | `Tatsuyato/ThaiVoice-Lite` | รหัส repo บน Hugging Face | คลังโมเดลต้นทาง |
| `THREADS` | `2` | `"auto"` หรือเลขจำนวนเต็ม `>= 1` | จำนวนเธรด CPU สำหรับ ONNX Runtime |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `coreml`, `dml`, `nnapi` | อุปกรณ์ประมวลผลของ ONNX Runtime |
| `DATA_DIR` | `./data` | พาธโฟลเดอร์ | โฟลเดอร์เก็บแคช (`hf/`, `voices/`, `outputs/`) |
| `PORT` | `8000` | ตัวเลขพอร์ต | พอร์ตเซิร์ฟเวอร์ HTTP |
| `MAX_TEXT_CHARS` | `1000` | เลขจำนวนเต็ม `>= 1` | ความยาวข้อความสูงสุดต่อคำขอ |
| `MAX_UPLOAD_MB` | `25` | เลขจำนวนเต็ม `>= 1` | ขนาดไฟล์เสียงอ้างอิงสูงสุดที่อัปโหลดได้ |
| `MODEL_CHECK_INTERVAL` | `3600` | เลขจำนวนเต็ม `>= 60` | ช่วงเวลาเช็กอัปเดตโมเดลอัตโนมัติ (วินาที) |
| `HF_HUB_OFFLINE` | `0` | `0` หรือ `1` | ตั้งเป็น `1` เมื่อรันแบบออฟไลน์เต็มรูปแบบ |
