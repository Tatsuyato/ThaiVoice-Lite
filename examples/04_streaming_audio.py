"""Example 4: Zero-Click Low-Latency Streaming (PCM16 + Streaming WAV Header)."""

from pathlib import Path
from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile, make_streaming_wav_header, pcm16_bytes


def main() -> None:
    model_dir = snapshot_download(
        repo_id="Tatsuyato/ThaiVoice-Lite",
        ignore_patterns=["samples/*", "*.wav"],
    )
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    exp = ThaiVoiceMobile(model_dir, variant="expressive", num_threads="auto", device="auto")

    story = (
        "เย้! ในที่สุดโปรเจกต์ของเราก็สำเร็จแล้ว ดีใจจังเลย! "
        "เมื่อวานเกือบจะท้อแล้วนะ รู้สึกเหนื่อยมากเลย... "
        "ห๊ะ?! มันสตรีมเสียงบน CPU ได้เร็วและเหมือนคนขนาดนี้เลยเหรอ?! "
        "ขอบคุณทุกคนมากนะคะที่เป็นกำลังใจให้เสมอค่ะ Thank you so much!"
    )

    out_wav = out_dir / "streamed_story.wav"
    header_written = False
    with open(out_wav, "wb") as f:
        for chunk_wav, sr, meta in exp.synthesize_stream(
            text=story,
            target_voice=f"{model_dir}/voice_profiles/thai_male.npy",
            emotion="auto",
            first_chunk_chars=28,
            chunk_chars=84,
        ):
            if not header_written:
                f.write(make_streaming_wav_header(sr))
                header_written = True
            f.write(pcm16_bytes(chunk_wav))
            print(
                f"chunk {meta['chunk_index'] + 1}/{meta['total_chunks']} | "
                f"emo={meta['emotion']}({meta['intensity']}) | role={meta['role']} | "
                f"dur={meta['dur_s']}s | TTFA={meta['ttfa_s']}s | text={meta['text']}"
            )
    print(f"Saved streaming WAV -> {out_wav}")


if __name__ == "__main__":
    main()
