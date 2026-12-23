"""Regenerate all paper figures from archived metrics (no GPU or model downloads)."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FILES = {
    "figure4_efficiency_FINAL.pdf":"figure1_efficiency.pdf",
    "figureA2_exactness_combined.pdf":"figure2_exactness.pdf",
    "figure2_mmlu.pdf":"figure3_mmlu_lr2e5.pdf",
    "figure10_mmlu_lr4e5.pdf":"figure4_mmlu_lr4e5.pdf",
    "figure4_tydiqa.pdf":"figure5_tydiqa.pdf",
    "figure9_samsum.pdf":"figure6_samsum.pdf",
}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reproduced" / "figures")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Work in a temporary staging directory so only final figures are delivered.
    with tempfile.TemporaryDirectory(prefix="ghostmatch_figures_") as tmp:
        stage = Path(tmp)
        for name in ("results", "tinyllama_trajectories_dump.txt", "naive_timing.json",
                     "ghost_timing.json", "zeroorder_phi2.csv", "end_to_end_step_times.csv"):
            source, target = ART / name, stage / name
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        for script in ("make_figure4_final.py", "restyle_figureA2.py", "make_result_figures.py"):
            subprocess.run([sys.executable, str(ROOT / "analysis" / script)], cwd=stage, check=True)
        for old, new in FILES.items():
            for ext in (".pdf", ".png"):
                source = stage / Path(old).with_suffix(ext)
                target = out / Path(new).with_suffix(ext)
                shutil.copy2(source, target)
    print(f"Reproduced six paper figures in {out}")

if __name__ == "__main__":
    main()
