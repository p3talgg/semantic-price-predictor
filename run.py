"""Run in fresh processes so only one model lives on the GPU at a time."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
RUN = Path(os.getenv("RUN", "artifacts"))
STAGES = [
    ("reader", ["train_encoder"]),
    ("qwen", ["train_qwen", "qwen"]),
    ("judge", ["train_qwen", "judge"]),
]


def run(label, script, *args):
    command = [sys.executable, "-u", "-m", script, *args]
    start = time.monotonic()
    parent = psutil.Process()
    peak = 0
    print(f"\n{label}", flush=True)
    with subprocess.Popen(command) as child:
        while child.poll() is None:
            rss = 0
            for p in [parent] + parent.children(recursive=True):
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            time.sleep(0.1)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    info = dict(seconds=round(time.monotonic() - start, 2), tree_rss_mib=round(peak / 2**20, 1))
    print(label, info, flush=True)
    return info


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["full", "predict", "test"], default="full", nargs="?")
    args = parser.parse_args()
    os.environ.setdefault("DATA", "data")
    os.environ.setdefault("MODELS", "artifacts/base")
    os.environ["RUN"] = str(RUN)
    if args.mode == "test":
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests")],
            check=True,
            cwd=ROOT,
        )
        return
    subprocess.run([sys.executable, "-m", "setup_models"], check=True)
    os.environ.update(
        OMP_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
    )
    RUN.mkdir(parents=True, exist_ok=True)
    report = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = {}
        if args.mode == "full":
            for name in ("qwen", "judge"):
                pending[name] = pool.submit(
                    subprocess.run,
                    [sys.executable, "-m", "src.dialogs", name],
                    check=True,
                )
        for name, command in STAGES:
            if args.mode == "full":
                if name in pending:
                    pending[name].result()
                report["train_" + name] = run("train " + name, *command, "train")
            report["predict_" + name] = run("predict " + name, *command, "predict")
    report["combine"] = run("combine", "src.combine")
    (RUN / (args.mode + "_resources.json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print("CSV", RUN / "answer.csv")


if __name__ == "__main__":
    main()
