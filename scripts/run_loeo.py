"""
Leave-one-event-out experiment driver. Prints (or runs with --execute) the full
train + evaluate command list for every held-out event x variant x seed.

    python scripts/run_loeo.py --events kerala2018 kodagu wayanad2024 \
        --variants raw sameseason harmonic --models siamese --losses bce_dice nnpu \
        --seeds 0 1 2 > loeo_commands.sh
    bash loeo_commands.sh && python scripts/summarize_runs.py

Expects data/ml_v2/<event>_<variant>/{train,validation,test} built with
scripts/rebuild_event_dataset.py (--mode blocked) for each event and variant.
"""
import argparse
import os
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["raw"])
    ap.add_argument("--models", nargs="+", default=["siamese"])
    ap.add_argument("--losses", nargs="+", default=["bce_dice"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--root", default="data/ml_v2")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    cmds = []
    for held in a.events:
        train_ev = [e for e in a.events if e != held]
        for var in a.variants:
            tr = " ".join(f"{a.root}/{e}_{var}/train" for e in train_ev)
            va = " ".join(f"{a.root}/{e}_{var}/validation" for e in train_ev)
            # the held-out event is evaluated on ALL of its patches (whatever splits exist)
            te = " ".join(d for d in (f"{a.root}/{held}_{var}/{s}" for s in ("train", "validation", "test"))
                          if os.path.isdir(d)) or f"{a.root}/{held}_{var}/test"
            for m in a.models:
                for loss in a.losses:
                    for s in a.seeds:
                        run = f"loeo_{held}_{m}_{var}_{loss}_s{s}"
                        cmds.append(f"python train.py --model {m} --loss {loss} --seed {s} "
                                    f"--train {tr} --val {va} --run_name {run}")
                        cmds.append(f"python evaluate.py --run runs/{run} --test {te} --name {held}")
    for c in cmds:
        print(c)
        if a.execute:
            subprocess.run(c, shell=True, check=True)


if __name__ == "__main__":
    main()
