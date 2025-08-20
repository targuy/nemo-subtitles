"""Top-level runner that chains extraction, transcription/translation, and SRT generation."""
import argparse
import os
from pathlib import Path
import json

from scripts.extract_audio import extract_audio
from scripts.transcribe_translate import transcribe_translate
from scripts.generate_srt import write_srt


def run_pipeline(input_mp4: str, output_srt: str, tmp_dir: str = "outputs", device: str = "cpu"):
    os.makedirs(tmp_dir, exist_ok=True)
    base = Path(input_mp4).stem
    wav_path = os.path.join(tmp_dir, f"{base}.wav")
    json_path = os.path.join(tmp_dir, f"{base}_segments.json")

    print("Extracting audio...")
    extract_audio(input_mp4, wav_path)

    print("Transcribing and translating...")
    segments = transcribe_translate(
        wav_path,
        device=device,
    )

    # normalize segments to list of dicts
    segs_out = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(segs_out, fh, ensure_ascii=False, indent=2)

    print("Generating SRT...")
    write_srt(segs_out, output_srt)

    print(f"Done. SRT saved to {output_srt}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to input MP4")
    p.add_argument("--output", required=True, help="Path to output SRT")
    p.add_argument("--device", default=os.getenv("DEVICE", "cpu"))
    p.add_argument("--model-asr", default=os.getenv("MODEL_ASR"), help="ASR model name/ID (overrides .env)")
    p.add_argument("--model-translation", default=os.getenv("MODEL_TRANSLATION"), help="Translation model name/ID (overrides .env)")
    p.add_argument("--min-silence-len", type=int, default=None, help="Minimum silence length (ms) for segmentation")
    p.add_argument("--silence-thresh", type=int, default=None, help="Silence threshold (dB) for segmentation")
    p.add_argument("--keep-silence", type=int, default=None, help="Keep silence (ms) around chunks")
    args = p.parse_args()

    # Set env overrides if provided
    if args.model_asr:
        os.environ["MODEL_ASR"] = args.model_asr
    if args.model_translation:
        os.environ["MODEL_TRANSLATION"] = args.model_translation
    if args.min_silence_len is not None:
        os.environ["MIN_SILENCE_LEN_MS"] = str(args.min_silence_len)
    if args.silence_thresh is not None:
        os.environ["SILENCE_THRESH_DB"] = str(args.silence_thresh)
    if args.keep_silence is not None:
        os.environ["KEEP_SILENCE_MS"] = str(args.keep_silence)

    run_pipeline(args.input, args.output, device=args.device)
