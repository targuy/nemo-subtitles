
nemo-subtitles
================

Pipeline: MP4 -> extract WAV -> English ASR (NeMo) -> translate to French (NeMo) -> generate SRT

What's included
- `scripts/` : helper scripts (audio extraction, transcription+translation stub, SRT generation)
- `run_pipeline.py` : small CLI to run the end-to-end flow
- `config/.env.example` : environment defaults and model placeholders
- `requirements.txt` : Python deps (edit NeMo package per Canary v2 instructions)
- `tests/` : minimal pytest tests

Quick start (macOS / zsh)
-------------------------
1) Create a venv and activate it:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) Copy the example env and update model names / API keys:

```bash
cp config/.env.example .env
# edit .env and set MODEL_ASR, MODEL_TRANSLATION, NEMO_API_KEY, DEVICE
```

4) Run the pipeline (example):

```bash
python run_pipeline.py --input path/to/video.mp4 --output subtitles.srt
```

Notes
-----
- This scaffold uses a placeholder/stub implementation for NeMo calls. Replace the stubs in `scripts/transcribe_translate.py` with the actual Canary v2 NeMo client calls and set the model names and credentials in `.env`.
- On macOS you need `ffmpeg` installed (Homebrew):

```bash
brew install ffmpeg
```

- If you have a CUDA-enabled GPU and a supported PyTorch build, set `DEVICE=cuda` in `.env` for faster inference.

- Whisper note: The default ASR in `config/.env.example` is set to `openai/whisper-small` for improved
	transcription accuracy. Whisper models are larger and may be slower on CPU. If you prefer a smaller
	or faster model, replace `MODEL_ASR` with a Wav2Vec2 model (e.g. `facebook/wav2vec2-base-960h`) or
	with a NeMo Canary ASR model if you have access.

Next steps
----------
- Fill in the NeMo Canary v2 model names and API key in `.env`.
- Replace the stubbed transcription/translation with real NeMo calls.

License: MIT
