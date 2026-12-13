import argparse
import subprocess
import sys

from dotenv import load_dotenv

import wandb
from art.util import get_env

parser = argparse.ArgumentParser(
    description="Evaluate every finished run of a sweep on the test split"
)
parser.add_argument("--sweep-id", required=True)
parser.add_argument("--llm", action="store_true", help="runs come from prompt_llm.py")
parser.add_argument(
    "--force", action="store_true", help="also re-evaluate runs that have test results"
)
args = parser.parse_args()

load_dotenv()
entity = get_env("WANDB_ENTITY")
project = get_env("WANDB_PROJECT")

script = "scripts/prompt_llm.py" if args.llm else "scripts/evaluate_transformer.py"
sweep = wandb.Api().sweep(f"{entity}/{project}/{args.sweep_id}")

failed = []
for run in sweep.runs:
    if run.state != "finished":
        print(f"Skipping {run.name} ({run.id}): state {run.state}")
        continue
    if "test_accuracy" in run.summary and not args.force:
        print(f"Skipping {run.name} ({run.id}): already evaluated")
        continue
    print(f"Evaluating {run.name} ({run.id})")
    result = subprocess.run([sys.executable, script, "--run-id", run.id], check=False)
    if result.returncode != 0:
        failed.append(run.id)

if failed:
    sys.exit(f"Evaluation failed for runs: {', '.join(failed)}")
