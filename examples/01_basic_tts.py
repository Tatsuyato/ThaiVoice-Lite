"""Example 1: Basic Thai, English, and Code-Switching TTS using ThaiVoice-Lite v4.2."""

from pathlib import Path
from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile


def main() -> None:
    model_dir = snapshot_download(
        repo_id="Tatsuyato/ThaiVoice-Lite",
        ignore_patterns=["samples/*", "*.wav"],
    )
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # 1. Fastest Siri-like Base Thai voice (24 kHz, no voice cloning)
    base_tts = ThaiVoiceMobile(model_dir, variant="base", num_threads="auto", device="auto")
    _, sr, stats = base_tts.synthesize(
        text="สวัสดีค่ะ วันนี้สภาพอากาศที่กรุงเทพมหานครแจ่มใส อุณหภูมิสามสิบสององศาเซลเซียส",
        output_wav=str(out_dir / "01_base_thai.wav"),
    )
    print(f"[base] sr={sr}Hz dur={stats['dur_s']}s rtf={stats['rtf']}")

    # 2. Human-Quality Lite v4.2 with Thai + English Code-Switching
    lite_tts = ThaiVoiceMobile(model_dir, variant="lite", num_threads="auto", device="auto")
    _, sr, stats = lite_tts.synthesize(
        text="วันนี้เราใช้ Google Colab รัน ONNX Runtime บน CPU แบบ offline สำเร็จแล้วครับ",
        target_voice=f"{model_dir}/voice_profiles/thai_male.npy",
        speed=1.0,
        tau=0.3,
        seed=42,
        output_wav=str(out_dir / "02_lite_codeswitch.wav"),
    )
    print(f"[lite] sr={sr}Hz dur={stats['dur_s']}s rtf={stats['rtf']}")


if __name__ == "__main__":
    main()
