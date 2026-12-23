"""Run a recorded extended-horizon task (or print the exact command with --dry-run)."""
import argparse, json, os, shlex, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "experiments" / "sft"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="job_list.json")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT/"runs"/"extended")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    path = Path(a.manifest)
    if not path.is_absolute():
        path = ROOT/"experiments"/"configurations"/path
    jobs = json.loads(path.read_text())
    if not 0 <= a.index < len(jobs):
        p.error(f"index must be between 0 and {len(jobs)-1}")
    j = jobs[a.index]
    cmd = [sys.executable, str(SFT/j["script"]),
           "--method", j["method"], "--model_path", j["model"],
           "--data_dir", str(a.data_dir.resolve()),
           "--subject", j["subject"] if j["task"] == "mmlu" else "sociology",
           "--fracinv", "2.0", "--percentage", "0.05", "--device", "cuda"]
    for key in ["n_val","n_test","batch_size","max_steps","num_train_epochs","eval_interval","logging_steps","seed"]:
        cmd.extend(["--"+key, str(j[key])])
    cmd.extend(["--model_dtype", j["dtype"], "--learning_rate", j["lr"],
                "--max_seq_length", str(j.get("max_seq_length", 512))])
    if j["method"] == "GREATS":
        cmd.extend(["--selection","second_order"])
    output = a.output_dir.resolve()
    # Each figure has a distinct output path; original task names sometimes collide.
    results = output / j["fig"] / "results"
    log = output / j["fig"] / "logs" / f'{j["method"]}_{j["subject"]}_seed{j["seed"]}_lr{j["lr"]}.log'
    env = dict(os.environ, GHOSTMATCH_RESULTS_DIR=str(results))
    print("GHOSTMATCH_RESULTS_DIR="+shlex.quote(str(results)),shlex.join(cmd), flush=True)
    if a.dry_run:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        subprocess.run(cmd,cwd=SFT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

if __name__ == "__main__":
    main()
