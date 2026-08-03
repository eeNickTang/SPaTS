from pathlib import Path

_PROMPT_DIR = Path(__file__).resolve().parent

with open(_PROMPT_DIR / "system_prompt.txt", "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

with open(_PROMPT_DIR / "rec.txt", "r", encoding="utf-8") as f:
    REC_PROMPT = f.read()

with open(_PROMPT_DIR / "det.txt", "r", encoding="utf-8") as f:
    DET_PROMPT = f.read()
