# Reproducing the disk, ring, shift and turn tests

Use Python 3.10+ and NumPy 1.24+ in the folder containing `section4.py`. The tests run on a CPU with fixed dictionaries. They need no photographs, downloads, training or random draws.

```sh
python -m pip install "numpy>=1.24"
python section4.py --check --output outputs/example
python section4.py --all --crossed --check --output outputs/section4
```

The first run compares the centered bounded 64 → 64 and 64 → 256 networks. In the latter, all 64 lower units show both ring effects at both offsets. At low contrast 233 of 241 responsive upper units pass both the shift and the turn test. Requiring both tests at both contrasts gives 230 of the full 256. The corresponding count for 64 → 64 is zero.

To select individual fits, try `python section4.py signed_l1-256 original-256 --check`. The names combine a training condition with the upper width (64, 256 or 400).

| Prefix | Activity rule in both layers | Patch mean in training |
| --- | --- | --- |
| bounded | Bounded ℓ₁ | Removed |
| nonnegative | Nonnegative ℓ₁ | Removed |
| beta | Beta | Removed |
| signed_l1 | Signed ℓ₁ | Removed |
| original | Bounded ℓ₁ | Retained |

The default test uses the training mean convention. `--all` selects the 15 saved fits. `--crossed` also switches mean treatment at test, with fresh calibration for each condition. A complete run solves 30 sets of joint inference problems and can take several minutes. If the numerical library uses many CPU threads, try setting `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` or `VECLIB_MAXIMUM_THREADS=1` before starting Python.

## Reading the results

Without `--output`, the program prints a summary and writes no result files. With it, `summary.csv` has two rows per fit and test condition. Disk offsets and grating contrasts are separate experiments paired by display order. Counts across both levels use the intersection of unit identities. A dash in the console denotes no responsive units. The files under each fit and mean convention use **one-based unit numbers** in saved order. Rerunning into the same folder replaces the corresponding CSV files.

| Paper comparison | Columns or files |
| --- | --- |
| Disk and ring effects (Figure 7) | `rings.csv` gives the chosen disk, blank, five drives, normalized effects and pass flags. Inspect lower unit 3 in bounded-256 at offset 0.10. |
| Shift and turn (Figure 8) | `upper_native.csv` gives the two-phase reference, shifted pair mean, largest orthogonal drive, and all eight phase drives at each orientation. Compare upper unit 1 across the two example networks. |
| Counts across widths | In `summary.csv`, compare `both_rings_at_both` and `both_grating_at_both` with full layer sizes. For one contrast use `both_grating` and `upper_responsive`. |
| Orientation selectivity (Figure 9) | `lower_magnitude.csv` and `upper_magnitude.csv` give the recalibrated peak turn test and axial orientation index (OSI). `lower_ring_and_turn` counts the overlap with both ring effects. |
| Appendix B controls | `drop25` and `drop75` vary the required drop. `strict` adds the orientation and first harmonic criteria to the 50% test. `upper_positive.csv` clips negative drives to zero before calibration. Use `--crossed` for the mean controls. |

## How the tests work

All images start on a 16 × 16 grid with background 0.5. For centered tests, subtract each image's own mean immediately before inference. The blank response is measured in the same condition. Both layers are inferred together for every stimulus. A drive is the response minus the blank.

- **Disk.** For each lower unit, select the largest drive over 256 centers, three radii and both polarities at offset 0.15. Signed fits select by magnitude and orient the subsequent drives by the selected sign. The two polarities can tie to numerical precision. Their labels may flip across platforms. Pixel coordinates start at zero.
- **Ring.** Test the selected disk at offsets 0.10 and 0.20. Compare a ring extending to radius 3 with the same total intensity change spread over every pixel outside the disk. Edge rings are clipped. With disk drive at least 0.01, the matching ring must reduce drive relative to its diffuse control and the opposite ring must increase it. Divide each effect by disk drive. `over10` requires both ratios to exceed 0.10.
- **Gratings.** Select position, frequency and bar orientation by mean response over four calibration phases at RMS 0.035, then choose the strongest of those phases. Sites 0–8 run left to right, then top to bottom. Use eight new phases starting at 22.5° in 45° steps at each test RMS. At the selected orientation require mean drive at least 0.01. The native tests also require a reference of at least 0.01.
- **Shift and turn.** Average the two new phases bracketing the chosen phase to obtain the reference. Compare with the pair half a cycle away and the maximum across all eight phases after a 90° turn. Each must be at most half the reference to pass its test. In the magnitude analysis use absolute drive throughout, including calibration, and compare the two peaks without imposing a shift test. Use the `peak_turn` column for this analysis.

## Numerical checks

`section4_models.npz` contains the two row dictionaries (`_D1`, `_D2`) and epoch (`_epoch`) for each fit. These are the study snapshots, including fits that reached the training limit. The lower layer has 64 units. The lower and upper penalties are 0.001 and 0.01. The program verifies the archive checksum before loading. The standalone solver uses double precision, zero initialization, accelerated proximal steps and active-set refinement. It checks feasibility and the optimality conditions against both reconstruction residuals. The maximum violation is recorded in `summary.csv`.

`--check` reads `section4_reference.csv` only after inference. It compares counts exactly and median orientation indices to absolute tolerance 10⁻⁷ against the original analyses. Undefined medians are blank. This checks the measurements from the fixed fits. It does not evaluate training convergence or estimate variation across independent fits.
