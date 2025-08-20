"""Generate an SRT file from segments."""
from pathlib import Path
from typing import List


def write_srt(segments: List[dict], out_path: str) -> None:
    p = Path(out_path)
    with p.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = seg["start"]
            end = seg["end"]
            text = seg["text"]
            def fmt_time(t: float) -> str:
                h = int(t // 3600)
                m = int((t % 3600) // 60)
                s = int(t % 60)
                ms = int((t - int(t)) * 1000)
                return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

            f.write(f"{i}\n{fmt_time(start)} --> {fmt_time(end)}\n{text}\n\n")


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser()
    p.add_argument("--input_json", required=True, help="JSON file with segments list")
    p.add_argument("--output", required=True, help="Path to output .srt")
    args = p.parse_args()

    segs = []
    with open(args.input_json, "r", encoding="utf-8") as fh:
        segs = json.load(fh)

    write_srt(segs, args.output)
