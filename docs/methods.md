# Training and verification

## What the archive contains

Each entry in [models.json](../pretrained/models.json) identifies a fit by prior, layer widths, penalty weights and training epoch. The SHA-256 value covers its compressed NumPy file. [catalog.py](../catalog.py) checks the digest on load. Each file contains only the following numerical arrays, with one-based layer suffixes.

| Key | Shape | Meaning |
| --- | --- | --- |
| <code>D1</code>, <code>D2</code> | units × inputs | Saved dictionary, with atoms in rows |
| <code>R1</code>, <code>R2</code> | units × 256 | Reference receptive fields estimated from Gaussian input |
| <code>cosine1</code>, <code>cosine2</code> | units | Signed cosine between independent half estimates. Undefined scores are NaN |
| <code>code1</code>, <code>code2</code> | units | Reference responses to the first Gaussian probe, used in the tests |

The second layer is present only in joint fits. The first-layer dictionary maps a lower activity row to an image. A second-layer atom has 64 entries, each a weight on a lower unit. Its image-space synthesis pattern is the corresponding row of $D_2D_1$. This is the row convention for the paper's column product $A_1 A_2$. Keep unit order fixed within a fit. Unit 15 need not play the same role across fits.

## Prepare the natural images

The paper used linear 16-bit **.iml** files from the [van Hateren collection](https://pirsquared.org/research/vhatdb/full/), described by [van Hateren and van der Schaaf (1998)](https://doi.org/10.1098/rspb.1998.0303). Obtain the files under the provider's terms and put them in one directory. [images.sha256](../images.sha256) lists the 110 filenames and expected digests. Use the original filenames and uncompressed bytes.

The [supplement script](../sampling.py) lists all 100 training and 10 held-out images. It also draws 200,000 training and 20,000 test locations with replacement. To print the training filenames or check each bank, run the following from the repository root.

~~~bash
python -c "import sampling; print(*sampling.train_images, sep='\n')"
python data.py images --split train
python data.py images --split test
~~~

Only the training images are required for fitting. The split checks above are independent. The loader verifies each file, decodes big-endian pixels, removes two pixels along each border, rescales the entire crop to [0,1] and applies $1-2^{-z/\bar{z}}$ using the crop mean. The checks compare the **uncentered** patch banks with their recorded digests. Floating-point math libraries can differ in the last bits of the exponential. A mismatch is reported explicitly. For the fits in this repository, subtract the mean of each patch after extraction. There is no spatial whitening or contrast normalization.

## Fit one or two layers

For a row of pixels $x$ and two rows of activities, minimize

$$
\tfrac12\|x-s_1D_1\|_2^2 + \lambda_1 \sum_j \phi(s_{1j}) +
\tfrac12\|s_1-s_2D_2\|_2^2 + \lambda_2 \sum_j \phi(s_{2j}).
$$

For one layer, omit the last two terms. The upper reconstruction depends on the lower activities, so both residuals enter the lower gradient. Both layers are inferred together, including when the dictionaries are fixed.

| Prior | Allowed activity | Cost per unit before multiplying by λ |
| --- | --- | --- |
| signed | Real | Absolute value |
| nonnegative | Nonnegative | Activity |
| bounded | [0, 1] | Activity |
| beta | [0, 1) | $-\log(1-s)$, with a numerical activity cap of $1-10^{-6}$ |

[train.py](../train.py) uses single precision, seed 0, independent PCG64 streams for Gaussian initialization and epoch shuffles, and unit-ball projection of each atom. The first epoch starts from zero activities. Later epochs reuse the previous codes for the same patches. Each of the 100 training passes selects one coordinate per layer and patch, from bottom to top, by largest absolute change. After four batches of 50,000 patches, the dictionary update uses ten cyclic sweeps and skips units with mean squared activity below $10^{-8}$.

For a full run, use the following example. Choose a different model name from the catalog to switch configuration. The full schedule is computationally expensive on a CPU.

~~~bash
python demo.py joint-bounded-64-256 --train-from images --epochs 40000 --probes 1000000
~~~

The training loop stops at the epoch limit or when all absolute slopes over the previous 1,000 epochs are at most $10^{-8}$ per epoch. These metrics are the mean objective, reconstruction cost and active fraction in each layer. A plateau in these metrics does not prove that the dictionary has converged. Fresh fits may differ in unit order, signs for the signed prior, individual features and stopping epoch. This implementation follows the algorithm, without attempting to reproduce a particular accelerator's floating-point trajectory.

## Measure receptive fields

[model.py](../model.py) implements joint inference for fixed dictionaries. [receptive_fields.py](../receptive_fields.py) presents the same ordered stream of independent standard Gaussian pixels to every model, with PCG64 seed 0. The draws are rounded to single precision. Keep the mean of each patch, add no offset and apply no clipping. The reference uses one million patches. The estimate for each unit is

$$
\widehat R_j = \frac{1}{N}\sum_{i=1}^N (x_i-\bar x)(s_{ij}-\bar s_j).
$$

The nominal variance is one. Means in this equation are across trials. The estimator retains signs and accumulates moments in double precision. The joint model rounds activities to single precision before accumulating. The signed cosine of fields from the first and second halves must reach 0.90 to pass. A zero field in either half fails the test. When reporting agreement with a stored reference, the demo separately reports the median across defined pairs.

The companion uses double-precision FISTA with adaptive restart for **both** depths. It initializes each trial at zero and checks the maximum step below $10^{-7}$ and the normalized proximal-gradient residual at most $10^{-5}$ (Appendix B.2). It raises an error if any trial exhausts the iteration limit. The study used splitting and refinement for these single-layer fits and FISTA with independent checks for the joint fits. The original maps are supplied unchanged. Similar objective values need not imply identical activity vectors.

## Validation scope

The release tests compare the objective on the first Gaussian probe with stored responses for each of the 16 configurations. The two notebooks also compare fresh estimates with the archived maps. In a CPU check of the bounded 64-unit layer at λ = 0.001, one million probes gave a relative Frobenius difference below $10^{-8}$ from the saved map and 64 of 64 repeatable fields. This check concerns a fixed dictionary. For the bounded 64 → 256 example, the short 4,096-probe run is useful for inspecting the calculation, but neither half alone was long enough to reproduce the published repeatability counts. The full joint probe run and full natural-image retraining were not repeated for this release.
