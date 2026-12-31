"""Example 5: Benchmark Active Providers, RTF, TTFA & Shared Session Cache (`cpu` vs `auto`)."""

from huggingface_hub import snapshot_download
from thaivoice_mobile import ThaiVoiceMobile


def main() -> None:
    model_dir = snapshot_download(
        repo_id="Tatsuyato/ThaiVoice-Lite",
        ignore_patterns=["samples/*", "*.wav"],
    )
    prof = f"{model_dir}/voice_profiles/thai_male.npy"
    text = "สวัสดีครับ ทดสอบความเร็วโมเดล ThaiVoice Studio เวอร์ชันสี่จุดสองบน ONNX Runtime ครับ"

    for device in ("cpu", "auto"):
        lite = ThaiVoiceMobile(model_dir, variant="lite", num_threads="auto", device=device)
        exp = ThaiVoiceMobile(model_dir, variant="expressive", num_threads="auto", device=device)
        print(f"\n=== device={device!r} | shared_vocoder={lite.voc_sess is exp.voc_sess} ===")
        print("  providers:", lite.active_providers)

        # Warmup
        _ = lite.synthesize("สวัสดีครับ", target_voice=prof)

        _, _, st_lite = lite.synthesize(text, target_voice=prof)
        print(f"  [lite]       dur={st_lite['dur_s']:.2f}s | total={st_lite['total_s']:.2f}s | RTF={st_lite['rtf']:.3f}")

        _, _, st_exp = exp.synthesize(text, target_voice=prof, emotion="warm")
        print(f"  [expressive] dur={st_exp['dur_s']:.2f}s | total={st_exp['total_s']:.2f}s | RTF={st_exp['rtf']:.3f}")

        first_meta = next(exp.synthesize_stream(text, target_voice=prof, emotion="auto"))[2]
        print(f"  [stream]     TTFA={first_meta['ttfa_s']:.3f}s (first chunk: {first_meta['text']!r})")


if __name__ == "__main__":
    main()
