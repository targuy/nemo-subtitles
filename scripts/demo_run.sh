#!/usr/bin/env bash
# Small demo wrapper to run pipeline on a sample file (user must provide sample.mp4)
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <input.mp4> <output.srt>"
  exit 1
fi

INPUT=$1
OUT=$2

python run_pipeline.py --input "$INPUT" --output "$OUT" --device cpu --workers 1

echo "Demo finished: $OUT"
