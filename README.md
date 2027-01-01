# Bounded sparse coding

Companion to **From Retina to Visual Cortex with Bounded Sparse Coding** by Honghao Shan.

What does a unit add to an image, and what makes it respond? The left column shows synthesis patterns. The right column shows receptive fields estimated from the responses to one million Gaussian noise patches. Compare the compact spots in the first layer with the oriented bands in the second.

![The first 16 units in each layer of the bounded 64-to-256 network. Each synthesis pattern is paired with the same unit's measured receptive field.](docs/comparison.png)

Each tile has its own symmetric scale. White is positive, black is negative and gray is zero. This is a subset of the model in Figure 6.

## Try the notebooks

Both notebooks start with the saved models. You can view the maps, change the prior and estimate new fields **without downloading any photographs**. Training on natural images is optional.

| Notebook | Explore | Run in your browser |
| --- | --- | --- |
| [One layer](single_layer.ipynb) | Compare four activity costs and change the width or penalty | [Open in Colab](https://colab.research.google.com/github/shanhonghao/bounded-sparse-coding/blob/main/single_layer.ipynb) |
| [Two layers](two_layer.ipynb) | Infer both layers together and compare 64 → 64 with 64 → 256 | [Open in Colab](https://colab.research.google.com/github/shanhonghao/bounded-sparse-coding/blob/main/two_layer.ipynb) |

## Run locally

Use Python 3.10 or newer. These commands run from a terminal on macOS or Linux.

```bash
git clone https://github.com/shanhonghao/bounded-sparse-coding.git
cd bounded-sparse-coding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Open the two grids in `outputs/joint-bounded-64-256/reference/`. Positions match left to right. Gold outlines mark fields that failed the split-half test or had an undefined score. The saved model has **64 of 64** repeatable fields in the first layer and **247 of 256** in the second. Four of the nine remaining upper units were silent. To run the notebooks locally, install `jupyterlab` in the same environment and start `jupyter lab`.

## Reproduce the Section 4 tests

Use the fixed dictionaries to run the disk, ring, shift and turn tests on synthetic images. Only NumPy is needed for these commands.

```bash
python section4.py --check --output outputs/example
python section4.py --all --crossed --check --output outputs/section4
```

The first command compares 64 → 64 with 64 → 256. The second tests all 15 fits twice, once with the patch mean removed and once with it retained. Both compare the results with the original analysis. See the [Section 4 guide](docs/section4.md) for individual fits, per-unit responses and the counts in Figures 7–9 and Appendix B. The separate Section 4 archive includes the five joint fits in the catalog below.

## Compare the original fits

```bash
python demo.py --list
python demo.py single-signed-64-0.001
python demo.py single-bounded-400-0.01
python demo.py joint-bounded-64-64
python demo.py joint-beta-64-256
```

The [catalog](pretrained/models.json) contains 16 fits trained on the same 200,000 centered patches of 16 × 16 pixels. The four priors are signed ℓ₁, nonnegative ℓ₁, bounded ℓ₁ and Beta. In a two-layer fit, the prior is the same in both layers.

| Units after the 256 pixels | Activity penalty | Fits | Connection to the paper |
| --- | --- | ---: | --- |
| 64 | 0.001 | 4 | Figures 3 and 4 |
| 400 | 0.01 | 4 | Figure 2 and Figures S3–S6 |
| 64 or 400 | Additional bounded ℓ₁ settings | 3 | Together with the rows above, all five settings in Figure 5 |
| 64 → 256 | 0.001, 0.01 | 4 | Figure 6 shows the bounded ℓ₁ fit |
| 64 → 64 | 0.001, 0.01 | 1 | Bounded ℓ₁ comparison without expansion |

### Estimate new receptive fields

```bash
python demo.py single-bounded-64-0.001 --probes 4096
python demo.py joint-bounded-64-256 --probes 4096
```

The short runs illustrate sampling noise. You may see every tile outlined in gold. For the paper's probe count, use `--probes 1000000`. Start with the 64-unit single layer. The joint and 400-unit models can take much longer. Each run saves grids and numerical arrays in a separate output folder by model and probe count.

### Learn the dictionaries

See [Training and verification](docs/methods.md) for the image manifest, preprocessing, original budgets and numerical differences. Once the linear image files are in `images/`, try a small run.

```bash
python demo.py single-bounded-64-0.001 --train-from images --patches 1024 --epochs 3 --probes 512
```

This exercises the learning procedure. It takes many more epochs to learn the paper's features. The companion uses a readable CPU implementation. The saved dictionaries preserve the actual units and their order, which can change in fresh training runs.

## Check the implementation

```bash
python -m unittest discover -s tests -v
```

The tests cover the patch draw, four priors, joint learning, inference, RF estimation, checksums and a reference Gaussian input for every fit. They also check the synthetic stimuli, joint inference and scoring used in Section 4. Run the commands above for the full numerical comparison. The silencing and electrophysiology analyses are outside this companion.

## Attribution and license

Please cite Honghao Shan, *From Retina to Visual Cortex with Bounded Sparse Coding*, and record the repository version or commit used. Yan Karklin shared the original image list and preprocessing code for the study. The [methods](docs/methods.md) credit the source dataset. OpenAI Codex assisted with the companion implementation, documentation and checks.

The original code is available under [MIT](LICENSE-MIT) **or** [Apache 2.0](LICENSE-APACHE), at your choice. See [LICENSE](LICENSE) for scope. The code licenses exclude the saved arrays, reference data and scientific figures. This repository contains no source photographs.
