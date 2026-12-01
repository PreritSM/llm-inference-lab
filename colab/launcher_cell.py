# Inference portfolio: Colab launcher. Paste this whole file into ONE Colab cell.
#
# Contract (see sprint/DECISIONS.md):
#   1. check the GPU and stop if it's wrong   2. clone ONE pushed commit   3. install pinned requirements
#   4. run ONE script with a hard < 60 min cap   5. results -> Google Drive   6. unassign in `finally`
# Secrets: add HF_TOKEN under Colab's key icon ("Secrets"). The repo is public, so cloning needs no token.
# The script must write each measurement immediately and skip existing ones (common.results).

# ---------------- EDIT THESE ----------------
TRACKER_ID = "#7a"                        # tracker row, used for the LOG.md line
PROJECT = "p07-speculative-decoding"      # folder in the repo
SCRIPT = "scripts/RUN_SCRIPT.py"          # path relative to PROJECT
SCRIPT_ARGS: list[str] = []               # e.g. ["--k", "3", "4"]
COMMIT = "FULL_40_CHAR_COMMIT_SHA"        # a pushed commit, never a branch name
EXPECTED_GPU = "L4"                       # substring of nvidia-smi name: T4 | L4 | A100-SXM4-40GB | A100-SXM4-80GB | RTX PRO 6000
REPO_URL = "https://github.com/PreritSM/inference-portfolio.git"  # public repo; TODO(verify) repo name
MAX_MINUTES = 55                          # hard cap for the script; whole cell must stay < 60
UNASSIGN_ON_EXIT = True                   # keep True for real runs
# --------------------------------------------

import os
import re
import shutil
import subprocess
import sys
import threading
import time

from google.colab import drive, runtime, userdata

UNITS_PER_HR = {"T4": 1.19, "L4": 1.71, "A100-SXM4-40GB": 5.40, "A100-SXM4-80GB": 7.52, "RTX PRO 6000": 8.71}
REPO_DIR = "/content/repo"
t0 = time.time()
gpu = ""


def sh(cmd: list[str], show: str | None = None) -> None:
    print("$", show or " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


try:
    # 1. Guard rails before spending anything else.
    if not re.fullmatch(r"[0-9a-f]{40}", COMMIT):
        raise RuntimeError("COMMIT must be a full 40-character SHA of a pushed commit")
    if MAX_MINUTES >= 60:
        raise RuntimeError("MAX_MINUTES must be < 60")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip()
    print("GPU:", gpu or "none")
    if EXPECTED_GPU.lower() not in gpu.lower():
        raise RuntimeError(f"Wrong GPU: expected {EXPECTED_GPU!r}, got {gpu!r}. Stopping.")

    # 2. Secrets and caches. The token goes into the environment only; never printed or written.
    os.environ["HF_HOME"] = "/content/hf"
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    os.environ["GIT_SHA"] = COMMIT

    # 3. Google Drive is for results only (weights come from Hugging Face).
    drive.mount("/content/drive")
    results_dir = f"/content/drive/MyDrive/inference-portfolio/results/{PROJECT}/{COMMIT[:12]}"
    os.makedirs(results_dir, exist_ok=True)
    os.environ["RESULTS_DIR"] = results_dir
    print("RESULTS_DIR:", results_dir)

    # 4. Exact commit.
    shutil.rmtree(REPO_DIR, ignore_errors=True)
    sh(["git", "clone", "--quiet", "--filter=blob:none", REPO_URL, REPO_DIR])
    sh(["git", "-C", REPO_DIR, "checkout", "--quiet", COMMIT])
    project_dir = f"{REPO_DIR}/{PROJECT}"

    # 5. Pinned requirements. The script runs in a subprocess, so torch upgrades need no runtime restart.
    sh([sys.executable, "-m", "pip", "install", "-q", "-e", REPO_DIR])
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", f"{project_dir}/requirements.txt"])

    # 6. Run one script: stream output to the cell and to a log on Drive, kill at the cap.
    log_path = f"{results_dir}/launcher-{time.strftime('%Y%m%d-%H%M%S')}.log"
    remaining = MAX_MINUTES * 60 - (time.time() - t0)
    if remaining <= 60:
        raise RuntimeError("Setup used up the time cap; nothing run")
    print(f"$ python {SCRIPT} {' '.join(SCRIPT_ARGS)}  (cap {remaining / 60:.0f} min)", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", SCRIPT, *SCRIPT_ARGS],
        cwd=project_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    killer = threading.Timer(remaining, proc.kill)
    killer.start()
    with open(log_path, "w") as log:
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
    rc = proc.wait()
    killer.cancel()
    if rc != 0:
        raise RuntimeError(f"Script exited with code {rc} (killed at cap if negative)")
    print("Run finished OK.")

finally:
    minutes = (time.time() - t0) / 60
    rate = next((u for name, u in UNITS_PER_HR.items() if name.lower() in gpu.lower()), None)
    gpu_label = next((name for name in UNITS_PER_HR if name.lower() in gpu.lower()), gpu or "?")
    if rate is not None:
        units = rate * minutes / 60
        print(f"Elapsed {minutes:.1f} min ≈ {units:.2f} units ≈ ${units * 0.10:.2f}")
        print("LOG.md row (fill Build hrs):")
        print(
            f"| {time.strftime('%Y-%m-%d')} | {TRACKER_ID} |  | Colab {gpu_label} | {minutes / 60:.2f} "
            f"| ${units * 0.10:.2f} (computed) | {PROJECT} {SCRIPT} @ {COMMIT[:8]} |"
        )
    else:
        print(f"Elapsed {minutes:.1f} min (unknown GPU rate)")
    try:
        drive.flush_and_unmount()  # make sure results reach Drive before the VM goes away
    except Exception as e:  # noqa: BLE001
        print("Drive flush skipped:", e)
    if UNASSIGN_ON_EXIT:
        runtime.unassign()
