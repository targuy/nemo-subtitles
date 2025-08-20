"""Extract audio from MP4 to WAV using ffmpeg-python."""
from pathlib import Path
import ffmpeg


def extract_audio(mp4_path: str, wav_path: str, sample_rate: int = 16000) -> None:
    mp4 = Path(mp4_path)
    wav = Path(wav_path)
    if not mp4.exists():
        raise FileNotFoundError(f"Input video not found: {mp4}")

    try:
        stream = ffmpeg.input(str(mp4))
        audio = stream.audio
        audio = ffmpeg.output(audio, str(wav), ar=sample_rate, ac=1)
        ffmpeg.run(audio, overwrite_output=True)
    except ffmpeg.Error as e:
        raise RuntimeError(f"ffmpeg error: {e.stderr.decode() if e.stderr else e}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to input MP4")
    p.add_argument("--output", required=True, help="Path to output WAV")
    p.add_argument("--rate", default=16000, type=int)
    args = p.parse_args()

    extract_audio(args.input, args.output, args.rate)
