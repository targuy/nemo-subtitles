"""Transcribe an input WAV and translate the English text to French using
Hugging Face transformers pipelines. This is a CPU/GPU-friendly implementation
that reads model names from environment variables (see `config/.env.example`).

It returns a list of Segment objects (start, end, text). Current implementation
produces a single segment spanning the whole audio duration. For production
use consider adding speech-segmentation / VAD to split into multiple segments.
"""
from pathlib import Path
from typing import List
import os
import tempfile
from multiprocessing import Manager
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from dotenv import load_dotenv

load_dotenv()

# Default models (can be overridden in config/.env)
MODEL_ASR = os.getenv("MODEL_ASR", "facebook/wav2vec2-base-960h")
MODEL_TRANSLATION = os.getenv("MODEL_TRANSLATION", "Helsinki-NLP/opus-mt-en-fr")

# Segmentation config (tweak in .env if desired)
MIN_SILENCE_LEN = int(os.getenv("MIN_SILENCE_LEN_MS", "700"))
SILENCE_THRESH = int(os.getenv("SILENCE_THRESH_DB", "-40"))
KEEP_SILENCE = int(os.getenv("KEEP_SILENCE_MS", "200"))
WORKERS = int(os.getenv("WORKERS", "1"))


class Segment:
    def __init__(self, start: float, end: float, text: str):
        self.start = float(start)
        self.end = float(end)
        self.text = text

    def to_srt_item(self, index: int) -> str:
        def fmt_time(t: float) -> str:
            h = int(t // 3600)
            m = int((t % 3600) // 60)
            s = int(t % 60)
            ms = int((t - int(t)) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        return f"{index}\n{fmt_time(self.start)} --> {fmt_time(self.end)}\n{self.text}\n\n"


def transcribe_translate(wav_path: str, device: str = "cpu") -> List[Segment]:
    """Transcribe the WAV at `wav_path` (English) and translate to French.

    Returns:
        List[Segment]: segments with start/end in seconds and translated text.
    """
    from transformers import pipeline
    from pydub import AudioSegment, silence

    wav = Path(wav_path)
    if not wav.exists():
        raise FileNotFoundError(f"WAV not found: {wav}")

    # load audio with pydub (requires ffmpeg installed)
    audio = AudioSegment.from_file(str(wav))
    duration = audio.duration_seconds

    # map device string to HF pipeline device id (-1 => cpu, >=0 => first gpu)
    device_id = -1 if (device is None or device == "cpu" or device == "-1") else 0

    # Prepare pipeline model names
    asr_model = os.getenv("MODEL_ASR", MODEL_ASR)
    translation_model = os.getenv("MODEL_TRANSLATION", MODEL_TRANSLATION)

    # Detect non-silent intervals to get accurate start/end timestamps
    nonsilent = silence.detect_nonsilent(
        audio,
        min_silence_len=MIN_SILENCE_LEN,
        silence_thresh=SILENCE_THRESH,
    )

    segments: List[Segment] = []

    if not nonsilent:
        # fallback: run ASR on whole file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio.export(tmp.name, format="wav")
            tmp_path = tmp.name
        try:
            # load lightweight pipelines locally for the fallback
            from transformers import pipeline as _pipeline
            _asr = _pipeline("automatic-speech-recognition", model=asr_model, device=device_id)
            _translator = _pipeline("translation", model=translation_model, device=device_id)
            asr_out = _asr(tmp_path)
            transcription = asr_out.get("text", "").strip() if isinstance(asr_out, dict) else str(asr_out).strip()
            tr_out = _translator(transcription)
            translated = tr_out[0].get("translation_text") if isinstance(tr_out, list) and tr_out else str(tr_out)
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return [Segment(0.0, duration, str(translated or ""))]

    # Prepare chunk temp files list
    chunk_files = []
    intervals = []
    for start_ms, end_ms in nonsilent:
        s_ms = max(0, start_ms - KEEP_SILENCE)
        e_ms = min(len(audio), end_ms + KEEP_SILENCE)
        chunk = audio[s_ms:e_ms]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            chunk.export(tmp.name, format="wav")
            chunk_files.append(tmp.name)
            intervals.append((s_ms / 1000.0, e_ms / 1000.0))

    results = []
    workers = WORKERS if WORKERS > 0 else 1

    def _worker_init(asr_m, tr_m, dev_id):
        global WORKER_ASR, WORKER_TRANSLATOR
        from transformers import pipeline as _pipeline
        WORKER_ASR = _pipeline("automatic-speech-recognition", model=asr_m, device=dev_id)
        WORKER_TRANSLATOR = _pipeline("translation", model=tr_m, device=dev_id)

    def _process_file(path_idx):
        # runs in worker process; receives (path, idx)
        path, idx = path_idx
        # if GPU_IDS provided, pick gpu based on idx
        gpu_ids_env = os.getenv("GPU_IDS", "")
        if gpu_ids_env:
            gpu_ids = [g.strip() for g in gpu_ids_env.split(",") if g.strip()]
            if gpu_ids:
                sel = gpu_ids[idx % len(gpu_ids)]
                os.environ["CUDA_VISIBLE_DEVICES"] = sel

        try:
            asr_out = WORKER_ASR(path)
            transcription = asr_out.get("text", "").strip() if isinstance(asr_out, dict) else str(asr_out).strip()
        except Exception:
            transcription = ""
        try:
            tr_out = WORKER_TRANSLATOR(transcription) if transcription else []
            translated = ""
            if isinstance(tr_out, list) and tr_out:
                first = tr_out[0]
                if isinstance(first, dict):
                    translated = first.get("translation_text") or first.get("text") or ""
                else:
                    translated = str(first)
            else:
                translated = str(tr_out) if tr_out else ""
        except Exception:
            translated = ""
        return translated

    # Process with progress bar and optional concurrency
    from tqdm import tqdm

    if workers == 1:
        for path in tqdm(chunk_files, desc="Processing chunks"):
            translated = None
            # load pipelines lazily to avoid reloading model many times
            from transformers import pipeline as _pipeline
            asr = _pipeline("automatic-speech-recognition", model=asr_model, device=device_id)
            translator = _pipeline("translation", model=translation_model, device=device_id)
            try:
                asr_out = asr(path)
                transcription = asr_out.get("text", "").strip() if isinstance(asr_out, dict) else str(asr_out).strip()
            except Exception:
                transcription = ""
            try:
                tr_out = translator(transcription) if transcription else []
                translated = ""
                if isinstance(tr_out, list) and tr_out:
                    first = tr_out[0]
                    if isinstance(first, dict):
                        translated = first.get("translation_text") or first.get("text") or ""
                    else:
                        translated = str(first)
                else:
                    translated = str(tr_out) if tr_out else ""
            except Exception:
                translated = ""
            results.append(translated)
    else:
        # pass (path, idx) pairs so worker can pick GPU by index
        path_idx_list = list(enumerate(chunk_files))
        # convert to (path, idx) tuples with path first
        path_idx_pairs = [(p, i) for i, p in path_idx_list]
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(asr_model, translation_model, device_id)) as ex:
            for translated in tqdm(ex.map(_process_file, path_idx_pairs), total=len(path_idx_pairs), desc="Processing chunks"):
                results.append(translated)

    # build segments list and cleanup temp files
    for (start, end), translated, path in zip(intervals, results, chunk_files):
        segments.append(Segment(start, end, str(translated or "")))
        try:
            os.remove(path)
        except Exception:
            pass

    return segments


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to input WAV")
    p.add_argument("--device", default=os.getenv("DEVICE", "cpu"))
    args = p.parse_args()

    segs = transcribe_translate(args.input, device=args.device)
    for i, s in enumerate(segs, start=1):
        print(s.to_srt_item(i))
