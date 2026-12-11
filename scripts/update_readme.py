"""Copy the generated leaderboard (reports/results/leaderboard.md) into README.md
between the LEADERBOARD markers, so the README never contains hand-typed scores."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- LEADERBOARD_START -->", "<!-- LEADERBOARD_END -->"

readme_path = ROOT / "README.md"
readme = readme_path.read_text(encoding="utf-8")
board = (ROOT / "reports" / "results" / "leaderboard.md").read_text(encoding="utf-8").strip()
before, rest = readme.split(START)
_, after = rest.split(END)
readme_path.write_text(f"{before}{START}\n{board}\n{END}{after}", encoding="utf-8")
print("README leaderboard updated")
