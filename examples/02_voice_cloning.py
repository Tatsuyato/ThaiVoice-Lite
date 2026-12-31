"""Example 2: Zero-Shot Voice Cloning — extract a 1 KB reusable `.npy` voice profile."""

import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/02_voice_cloning.py <reference_audio.wav>")
        sys.exit(1)

    ref_audio = Path(sys.argv[1])
    model_dir = snapshot_download(
        repo_id="Tatsuyato/ThaiVoice-Lite",
        ignore_patterns=["samples/*", "*.wav"],
    )
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    tts = ThaiVoiceMobile(model_dir, variant="lite", num_threads="auto", device="auto")

    # Step 1: Extract a reusable ~1 KB voice profile once (3-10s clean audio recommended)
    profile_path = out_dir / "custom_speaker.npy"
    tts.extract_voice_profile(str(ref_audio), save_path=str(profile_path))
    print(f"Saved 1 KB speaker embedding -> {profile_path} ({profile_path.stat().st_size} bytes)")

    # Step 2: Reuse the saved `.npy` profile for Thai 5-tones and English
    _, sr, stats = tts.synthesize(
        text="มา ม่า ม้า หมา และ คา ข่า ค่า ค้า ขา ทดสอบการโคลนเสียงภาษาไทยครับ",
        target_voice=str(profile_path),
        tau=0.28,
        seed=42,
        output_wav=str(out_dir / "cloned_thai.wav"),
    )
    print(f"[cloned TH] sr={sr}Hz dur={stats['dur_s']}s rtf={stats['rtf']}")

    _, sr, stats = tts.synthesize(
        text="Hello everyone! Welcome to ThaiVoice Studio, a fast bilingual voice cloning engine.",
        target_voice=str(profile_path),
        tau=0.28,
        seed=42,
        output_wav=str(out_dir / "cloned_en.wav"),
    )
    print(f"[cloned EN] sr={sr}Hz dur={stats['dur_s']}s rtf={stats['rtf']}")


if __name__ == "__main__":
    main()
