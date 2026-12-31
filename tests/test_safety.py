from pathlib import Path

def test_no_telethon_dependency():
    root = Path(__file__).resolve().parents[1]
    requirements = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "telethon" not in requirements

def test_env_is_ignored():
    root = Path(__file__).resolve().parents[1]
    assert ".env" in (root / ".gitignore").read_text(encoding="utf-8")
