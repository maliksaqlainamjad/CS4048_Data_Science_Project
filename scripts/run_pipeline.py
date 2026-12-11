"""Re-run the whole project from the raw CSV files.

Executes the five notebooks in order (each saves its figures/results), then
builds the PDF report and the slides.

usage (from the project root):
    python scripts/run_pipeline.py            # everything (~25-30 minutes)
    python scripts/run_pipeline.py --docs     # only rebuild report + slides
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["01_data_cleaning", "02_eda", "03_feature_engineering", "04_modeling",
             "05_evaluation_explainability"]


def run(command):
    print(">>", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    if not (ROOT / "data" / "raw" / "application_train.csv").exists():
        sys.exit("data/raw/application_train.csv not found - see README 'Dataset download'.")
    if "--docs" not in sys.argv:
        for name in NOTEBOOKS:
            start = time.time()
            run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                 "--ExecutePreprocessor.timeout=7200", f"notebooks/{name}.ipynb"])
            print(f"   {name} finished in {time.time() - start:.0f}s", flush=True)
    run([sys.executable, "scripts/build_report.py"])
    run([sys.executable, "scripts/build_slides.py"])
    run([sys.executable, "scripts/update_readme.py"])


if __name__ == "__main__":
    main()
