from scripts.extract_audio import extract_audio
from pathlib import Path
import os

def test_extract_audio_creates_wav(tmp_path):
    # Create a tiny silent wav using ffmpeg via command line as a fixture
    mp4 = tmp_path / "test.mp4"
    wav = tmp_path / "out.wav"

    # Use ffmpeg to create a 1-second silent mp4
    cmd = f"ffmpeg -f lavfi -i anullsrc=r=16000:cl=mono -t 1 -c:a aac {mp4} -y"
    res = os.system(cmd)
    assert res == 0

    extract_audio(str(mp4), str(wav), sample_rate=16000)
    assert wav.exists()
    assert wav.stat().st_size > 0
