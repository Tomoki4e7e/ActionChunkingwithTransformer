"""評価の入力 -> out/（why_touch_unused/data.py と同じ）"""
from pathlib import Path
TP=Path(__file__).resolve().parent; exec((TP.parent/'why_touch_unused/data.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{TP}')",1))
