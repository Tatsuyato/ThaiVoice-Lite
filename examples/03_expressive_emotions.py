"""Example 3: Expressive v4.2 — All 6 Emotions, Auto-Emotion & Monotonic Intensity Control."""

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

    exp = ThaiVoiceMobile(model_dir, variant="expressive", num_threads="auto", device="auto")

    scripts = {
        "neutral": "วันนี้สภาพอากาศที่กรุงเทพมหานครแจ่มใส อุณหภูมิสามสิบสององศาเซลเซียส",
        "happy": "เย้! สอบผ่านแล้ว ดีใจสุดๆ ไปเลยค่ะ! วันนี้เป็นวันที่ดีมากจริงๆ",
        "sad": "เสียใจด้วยนะ วันนี้รู้สึกเหนื่อยและเหงาจังเลย... ไม่รู้จะทำยังไงต่อดี",
        "angry": "หยุดเดี๋ยวนี้! ฉันบอกกี่ครั้งแล้วว่าอย่าทำแบบนี้! ไม่ไหวแล้วนะ!",
        "surprised": "ห๊ะ?! จริงเหรอเนี่ย โมเดลเล็กแค่นี้แต่พูดชัดขนาดนี้เลยเหรอ?!",
        "warm": "ขอบคุณมากนะคะ พักผ่อนเยอะๆ นะ เป็นห่วงและเป็นกำลังใจให้เสมอค่ะ",
    }

    for emotion, text in scripts.items():
        _, sr, stats = exp.synthesize(
            text=text,
            emotion=emotion,
            intensity=0.85,
            output_wav=str(out_dir / f"emotion_{emotion}.wav"),
        )
        print(f"[{emotion:9s}] dur={stats['dur_s']}s rtf={stats['rtf']}")

    # Smooth Auto-Emotion transition across neutral -> happy -> warm
    story = (
        "วันนี้เป็นวันทำงานปกติธรรมดาครับ "
        "แต่พอได้ยินข่าวดีนี้แล้วดีใจสุดๆ ไปเลย! "
        "ขอบคุณทุกคนมากนะคะที่เป็นกำลังใจให้เสมอค่ะ"
    )
    _, sr, stats = exp.synthesize(
        text=story,
        emotion="auto",
        output_wav=str(out_dir / "emotion_auto_smooth.wav"),
    )
    print(f"[auto] dur={stats['dur_s']}s detected={stats['emotions']}")


if __name__ == "__main__":
    main()
