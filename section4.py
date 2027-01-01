"""Reproduce the disk, ring, shift and turn tests from the saved joint fits."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from section4_solver import Solver

HERE = Path(__file__).resolve().parent
MODELS = HERE / "section4_models.npz"
DIGEST = "4ac085ba9fbdb158b4f9eeff32361751e952ddd71db611f8cf16d1afc38b0ab5"
OFFSETS = (0.10, 0.20)
RMS = (0.035, 0.070)
CENTERS = (3.75, 7.5, 11.25)
FREQ = (0.1, 0.2, 0.3)
ANGLES = np.arange(12) * np.pi / 12
Y, X = np.indices((16, 16), dtype=float)
KEYS = [f"{p}-{n}" for p in ("bounded", "nonnegative", "beta", "signed_l1", "original")
        for n in (64, 256, 400)]


def masks(row, col, radius):
    r2 = (Y - row)**2 + (X - col)**2
    disk = r2 <= radius**2
    return disk, (r2 <= 9) & ~disk


def disk_bank():
    images, labels = [np.full((16, 16), 0.5)], []
    for row, col in np.ndindex(16, 16):
        for radius in (1., 1.5, 2.):
            disk, _ = masks(row, col, radius)
            for polarity in (1, -1):
                images.append(0.5 + 0.15 * polarity * disk)
                labels.append((row, col, radius, polarity))
    return np.stack(images), labels


def surrounds(label, offset):
    """Keep the total added intensity fixed when spreading the ring."""
    row, col, radius, polarity = label
    disk, ring = masks(row, col, radius)
    amp = polarity * offset
    spot = 0.5 + amp * disk
    diffuse = amp * ring.sum() / (~disk).sum() * (~disk)
    return np.stack([spot, spot + amp * ring, spot - amp * ring,
                     spot + diffuse, spot - diffuse])


def grating_bank():
    """Four calibration phases, then eight new phases at each of two RMS levels."""
    cal, test = [], []
    for cy in CENTERS:
        for cx in CENTERS:
            u, v = X - cx, Y - cy
            aperture = np.exp(-0.5 * (u*u + v*v) / 2.88**2)
            for freq in FREQ:
                for angle in ANGLES:
                    cycle = (v*np.cos(angle) - u*np.sin(angle)) * (2*np.pi*freq)
                    for bank, phases in ((cal, np.arange(4) * np.pi / 2),
                                         (test, np.pi/8 + np.arange(8) * np.pi / 4)):
                        wave = np.cos(cycle + phases[:, None, None])
                        dc = np.einsum("phw,hw->p", wave, aperture) / aperture.sum()
                        pattern = aperture * (wave - dc[:, None, None])
                        bank.append(pattern / np.sqrt((pattern**2).mean((1, 2), keepdims=True)))
    train, probe = np.concatenate(cal), np.concatenate(test)
    return 0.5 + np.concatenate([RMS[0]*train, RMS[0]*probe, RMS[1]*probe])


def infer(solver, images, mode):
    x = images.reshape(-1, 256)
    if mode == "centered":
        x = x - x.mean(axis=1, keepdims=True)
    return solver.solve(x)


def disk_scores(solver, mode, cal, labels):
    evoked = cal[1:] - cal[0]
    units = np.arange(64)
    best = (abs(evoked) if solver.signed else evoked).argmax(axis=0)
    # A negative signed calibration response defines the positive drive direction.
    direction = np.where(solver.signed & (evoked[best, units] < 0), -1, 1)
    tied = abs(abs(evoked[best, units]) - abs(evoked[best ^ 1, units])) <= 1e-9
    chosen = [labels[k] for k in best]
    result = []
    for offset in OFFSETS:
        images = np.stack([surrounds(label, offset) for label in chosen])
        raw, _ = infer(solver, images, mode)
        response = raw.reshape(64, 5, 64)[units, :, units]
        d, same, opp, spread, reverse = (response.T - cal[0]) * direction
        eligible = d >= 0.01
        denom = np.where(eligible, d, np.nan)
        p, q = (spread - same) / denom, (opp - reverse) / denom
        row, col, radius, polarity = np.array(chosen).T
        result.append(dict(row=row, col=col, radius=radius, polarity=polarity,
                           polarity_tied=tied, direction=direction, blank=cal[0], disk=d,
                           matching_ring=same, opposite_ring=opp, matching_diffuse=spread,
                           opposite_diffuse=reverse, eligible=eligible, suppression=p,
                           facilitation=q, both=(p > 0) & (q > 0), over10=(p > .1) & (q > .1),
                           complete=(row >= 3) & (row < 13) & (col >= 3) & (col < 13)))
    return result


def measure(key, mode, archive, disks, labels, gratings):
    prior = key.split("-")[0]
    solver = Solver(archive[key + "_D1"], archive[key + "_D2"],
                    "bounded" if prior == "original" else prior)
    cal, blank_upper = infer(solver, disks, mode)
    rings = disk_scores(solver, mode, cal, labels)
    lower, upper = infer(solver, gratings, mode)
    return rings, lower, upper, cal[0], blank_upper[0], solver.max_violation


def grating_scores(raw, blank, readout):
    """Select settings once per readout. Every unit keeps its own phase reference."""
    if readout == "native":
        # Average activities before subtracting the blank, as in the original analysis.
        values, baseline = raw, blank
    elif readout == "magnitude":
        values, baseline = abs(raw - blank), np.zeros_like(blank)
    elif readout == "positive":
        values, baseline = np.maximum(raw - blank, 0.), np.zeros_like(blank)
    else:
        raise ValueError(readout)
    n = raw.shape[1]
    cal = values[:1296].reshape(324, 4, n)
    best = cal.mean(axis=1).argmax(axis=0)
    j = np.arange(n)
    phase = cal[best, :, j].argmax(axis=1)
    site, freq, angle = np.unravel_index(best, (9, 3, 12))
    near = (2 * phase[:, None] + [-1, 0]) % 8
    test = values[1296:].reshape(2, 27, 12, 8, n)
    native = raw[1296:].reshape(test.shape)
    result = []
    for i in range(2):
        curves = test[i, best // 12, :, :, j]
        pref = curves[j, angle]
        orth = curves[j, (angle + 6) % 12]
        means = curves.mean(axis=2) - baseline[:, None]
        drive = means[j, angle]
        ref = pref[j[:, None], near].mean(axis=1) - baseline
        shift = pref[j[:, None], (near + 4) % 8].mean(axis=1) - baseline
        turn = orth.max(axis=1) - baseline
        peak = pref.max(axis=1) - baseline
        on = drive >= .01
        good = on & (ref >= .01)
        weights = np.maximum(0., means)
        osi = abs(weights @ np.exp(2j * ANGLES)) / np.where(on, weights.sum(axis=1), np.nan)
        passed = good & (np.maximum(shift, turn) <= .5 * ref)
        original = native[i, best // 12, angle, :, j]
        harmonic = 2 * abs(np.fft.fft(original)[:, 1]) > original.sum(axis=1)
        row = dict(site=site, frequency=np.array(FREQ)[freq], degrees=15*angle,
                   phase_degrees=90*phase, blank=blank, mean_drive=drive,
                   responsive=on, reference=ref, shifted=shift, turned=turn,
                   phase=good & (shift <= .5 * ref), turn=good & (turn <= .5 * ref),
                   both=passed, drop25=good & (np.maximum(shift, turn) <= .75 * ref),
                   drop75=good & (np.maximum(shift, turn) <= .25 * ref),
                   osi=osi, strict=passed & (osi > .5) & harmonic, peak=peak,
                   peak_turn=on & (peak >= .01) & (turn <= .5 * peak),
                   raw_max=native[i].max(axis=(0, 1, 2)))
        for k in range(8):
            row[f"preferred_{k}"] = pref[:, k] - baseline
            row[f"orthogonal_{k}"] = orth[:, k] - baseline
        result.append(row)
    return result


def median_osi(data):
    v = data["osi"][data["responsive"]]
    return np.median(v) if len(v) else None


def summarize(key, mode, epoch, rings, scores, error):
    def paired(rows):
        return (rows[0]["both"] & rows[1]["both"]).sum()

    native = scores["upper_native"]
    for i, (offset, rms) in enumerate(zip(OFFSETS, RMS)):
        d, g = rings[i], native[i]
        lo, hi = scores["lower_magnitude"][i], scores["upper_magnitude"][i]
        joint = d["both"] & lo["peak_turn"]
        yield dict(key=key, test=mode, offset=offset, rms=rms,
                   disk_eligible=d["eligible"].sum(), both_rings=d["both"].sum(),
                   both_over_10pct=d["over10"].sum(), both_rings_at_both=paired(rings),
                   upper_responsive=g["responsive"].sum(), phase=g["phase"].sum(),
                   turn=g["turn"].sum(), both_grating=g["both"].sum(),
                   both_grating_at_both=paired(native), drop25=g["drop25"].sum(),
                   drop75=g["drop75"].sum(), magnitude_lower_eligible=lo["responsive"].sum(),
                   magnitude_lower_turn=lo["peak_turn"].sum(), lower_ring_and_turn=joint.sum(),
                   magnitude_upper_eligible=hi["responsive"].sum(),
                   magnitude_upper_turn=hi["peak_turn"].sum(),
                   positive_paired_at_both=paired(scores["upper_positive"]),
                   native_osi=median_osi(g), magnitude_lower_osi=median_osi(lo),
                   magnitude_upper_osi=median_osi(hi), epoch=epoch,
                   strict=g["strict"].sum(), complete=d["complete"].sum(),
                   complete_joint=(d["complete"] & joint).sum(),
                   lower_max=lo["raw_max"].max(), upper_max=hi["raw_max"].max(),
                   max_violation=error)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def unit_csv(path, rows, name, levels):
    records = []
    for level, data in zip(levels, rows):
        for j, values in enumerate(zip(*data.values()), start=1):
            records.append({name: level, "unit": j, **dict(zip(data, values))})
    write_csv(path, records)


def check(rows):
    """Use the archived summaries only after all predictions have been made."""
    with (HERE / "section4_reference.csv").open(encoding="utf-8") as f:
        reference = list(csv.DictReader(f))
    for row in rows:
        expected, = [r for r in reference if r["key"] == row["key"] and
                     r["test"] == row["test"] and float(r["rms"]) == row["rms"]]
        for field, value in expected.items():
            got = row[field]
            if field.endswith("_osi"):
                ok = (got is None if not value else
                      got is not None and abs(got - float(value)) <= 1e-7)
            elif field in ("offset", "rms"):
                ok = float(value) == got
            else:
                ok = str(got) == value
            if not ok:
                raise ValueError(f"{row['key']} {row['test']} {row['rms']} "
                                 f"{field}: got {got}, expected {value}")
    print(f"Verified {len(rows)} rows against the archived analysis.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="fit names, default bounded-64 bounded-256")
    parser.add_argument("--all", action="store_true", help="run all 15 fits")
    parser.add_argument("--crossed", action="store_true", help="also switch the test mean and recalibrate")
    parser.add_argument("--output", type=Path, help="directory for summary and per-unit CSV files")
    parser.add_argument("--check", action="store_true", help="compare with the archived counts and medians")
    args = parser.parse_args()
    if args.models and args.all:
        parser.error("choose model names or --all")
    if set(args.models) - set(KEYS):
        parser.error("valid fits are " + ", ".join(KEYS))
    keys = KEYS if args.all else args.models or KEYS[:2]
    if hashlib.sha256(MODELS.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dictionary archive checksum")
    disks, labels = disk_bank()
    gratings = grating_bank()
    rows = []
    print("fit             mean      disk  rings   RMS  shift turn joint/resp  joint at both")
    with np.load(MODELS, allow_pickle=False) as archive:
        for key in keys:
            modes = ["centered", "retained"]
            if key.startswith("original-"):
                modes.reverse()
            for mode in modes if args.crossed else modes[:1]:
                rings, lo, hi, bl, bh, error = measure(key, mode, archive, disks, labels, gratings)
                scores = {"upper_native": grating_scores(hi, bh, "native"),
                          "upper_positive": grating_scores(hi, bh, "positive"),
                          "upper_magnitude": grating_scores(hi, bh, "magnitude"),
                          "lower_magnitude": grating_scores(lo, bl, "magnitude")}
                epoch = int(archive[key + "_epoch"].item())
                for r in summarize(key, mode, epoch, rings, scores, error):
                    rows.append(r)
                    ratio = f"{r['both_grating']}/{r['upper_responsive']}" if r["upper_responsive"] else "–"
                    print(f"{key:16}{mode:9}{r['offset']:.2f} {r['both_rings']:5}  {r['rms']:.3f} "
                          f"{r['phase']:5} {r['turn']:4} {ratio:>10} {r['both_grating_at_both']:8}", flush=True)
                if args.output:
                    path = args.output / key / mode
                    path.mkdir(parents=True, exist_ok=True)
                    unit_csv(path / "rings.csv", rings, "offset", OFFSETS)
                    for name, data in scores.items():
                        unit_csv(path / (name + ".csv"), data, "rms", RMS)
    if args.output:
        write_csv(args.output / "summary.csv", rows)
    if args.check:
        check(rows)


if __name__ == "__main__":
    main()
