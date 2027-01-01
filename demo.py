"""Render the saved fits, measure responses from scratch or train on photographs."""
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from catalog import MODELS, load
from receptive_fields import estimate, cosine
from visualization import plot_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="joint-bounded-64-256", choices=sorted(MODELS))
    parser.add_argument("--list", action="store_true", help="show all model names and exit")
    parser.add_argument("--probes", type=int, help="estimate new fields from this many Gaussian patches")
    parser.add_argument("--train-from", type=Path, metavar="DIR", help="folder of original .iml photographs")
    parser.add_argument("--patches", type=int, default=200_000, help="training patch count")
    parser.add_argument("--epochs", type=int, help="maximum epochs when retraining")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.list:
        print(*sorted(MODELS), sep="\n")
        return
    if args.probes is not None and (args.probes < 4 or args.probes % 2):
        parser.error("--probes must be an even integer >= 4")
    if args.train_from and (not args.epochs or args.epochs < 1 or not args.probes):
        parser.error("retraining requires --epochs and --probes for the new fit")
    if not args.train_from and (args.epochs is not None or args.patches != 200_000):
        parser.error("--epochs and --patches need --train-from")

    run = load(args.name)
    output = args.output / args.name
    if args.train_from:
        from data import prepare
        from train import fit

        def progress(record):
            if record["epoch"] == 1 or record["epoch"] % 100 == 0:
                print(f"Epoch {record['epoch']}, objective {record['objective']:.6g}", flush=True)

        x = prepare(args.train_from, count=args.patches)
        ds, history = fit(x, MODELS[args.name]["widths"], run.prior, run.penalties,
                          max_epochs=args.epochs, callback=progress)
        run = replace(run, dictionaries=ds, epoch=len(history), first_codes=())
        print("Stopped at", run.epoch, "plateau" if history[-1]["plateau"] else "epoch limit")
        output /= f"trained-{len(x)}-patches-{run.epoch}-epochs"
    if args.probes:
        output /= f"estimated-{args.probes}"
        print(f"Estimating RFs from {args.probes:,} probes", flush=True)
        fields, scores = estimate(run.dictionaries, run.prior, run.penalties, n_probes=args.probes)
        if not args.train_from:
            for i, (new, saved) in enumerate(zip(fields, run.fields), 1):
                print(f"Layer {i} median cosine vs. reference (defined pairs): "
                      f"{np.nanmedian(cosine(new, saved)):.4f}")
        run = replace(run, fields=fields, cosines=scores)
    else:
        output /= "reference"

    output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for i, (fig, scores) in enumerate(zip(plot_fit(run), run.cosines), 1):
        print(f"Layer {i}: {sum(scores >= .90)}/{len(scores)} repeatable")
        fig.savefig(output / f"layer-{i}.png", dpi=175, bbox_inches="tight")
        plt.close(fig)
        arrays[f"D{i}"] = run.dictionaries[i-1]
        arrays[f"R{i}"] = run.fields[i-1]
        arrays[f"cosine{i}"] = scores
    if args.probes:
        np.savez_compressed(output / "results.npz", **arrays, epoch=run.epoch,
                            prior=run.prior, penalties=run.penalties, probes=args.probes)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
