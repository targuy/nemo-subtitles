from scripts.generate_srt import write_srt
from pathlib import Path

def test_write_srt(tmp_path):
    out = tmp_path / "out.srt"
    segs = [{"start": 0.0, "end": 1.5, "text": "Bonjour"}, {"start": 2.0, "end": 3.0, "text": "Au revoir"}]
    write_srt(segs, str(out))
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "Bonjour" in text
    assert "Au revoir" in text
