"""S1/S2: run two isolated Kaggle experiments on the frozen lab runner.

Upload this file as a private Kaggle script with GPU T4 and Internet enabled.
It trains a weak-verifier control and a GRPO control with only online Dynamic
Sampling added. It writes a portable t3d22-bonus.zip under /kaggle/working.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


REPO_URL = (
    "https://github.com/Thinh010705/"
    "K5-L3B-Track3-Day22-NguyenNangThinh-2A202604028-PostTrainingRL.git"
)
ROOT = Path("/kaggle/working/t3d22-bonus-repo")
OUTPUT = Path("/kaggle/working/t3d22-bonus-work")
EXPORT = Path("/kaggle/working/t3d22-bonus-export")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def command(*args):
    """Run one checked command inside the cloned lab repository."""
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    """Clone the exact fork, train two controls, and export their evidence."""
    subprocess.run(["git", "clone", "--branch", "main", REPO_URL, str(ROOT)], check=True)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    command("-m", "pip", "install", "-r", "requirements-gpu.txt")
    command("-m", "gpu.preflight", "--precision", "fp16")
    command("run.py", "make-data", "--seed", "22")

    experiments = (
        ("extra-weak", "weak", None),
        ("abl_online_sampling", "grpo", "configs/ablation/online_sampling.yaml"),
    )
    for name, variant, override in experiments:
        arguments = ["-m", "gpu.run", "--action", "train", "--variant", variant,
                     "--precision", "fp16", "--seed", "22",
                     "--run-dir", OUTPUT / "results" / name,
                     "--adapter-dir", OUTPUT / "adapters" / name]
        if override:
            arguments.extend(("--override", override))
        command(*arguments)
        manifest = json.loads((OUTPUT / "results" / name / "manifest.json").read_text())
        if manifest["train"][variant]["config"]["max_steps"] != 60:
            raise ValueError(f"{name} không đủ 60 bước")

    EXPORT.mkdir(parents=True, exist_ok=True)
    (EXPORT / "source_commit.txt").write_text(commit + "\n", encoding="utf-8")
    for name, _, _ in experiments:
        shutil.copytree(OUTPUT / "results" / name, EXPORT / "results" / name,
                        ignore=shutil.ignore_patterns("trainer", "*.tmp", ".manifest.lock"))
        shutil.copytree(OUTPUT / "adapters" / name, EXPORT / "adapters" / name)
    print(shutil.make_archive("/kaggle/working/t3d22-bonus", "zip", root_dir=EXPORT))


if __name__ == "__main__":
    main()
