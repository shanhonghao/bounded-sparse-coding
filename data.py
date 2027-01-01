"""Build Appendix B.1 patches from the original linear van Hateren .iml files.

Obtain the files listed in images.sha256 from https://pirsquared.org/research/vhatdb/full/.
Only training from photographs needs them. Gaussian RF estimation uses separate inputs.
"""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

import sampling


def _checksums():
    lines = Path(__file__).with_name("images.sha256").read_text().splitlines()
    return {name: digest for digest, name in (line.split() for line in lines)}


def _image(path, expected):
    """Read unsigned big-endian pixels and apply the cone to the whole crop."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the original linear image")
    image = np.frombuffer(raw, dtype=">u2").reshape(1024, 1536)
    crop = image[2:-2, 2:-2].astype(np.float32)
    span = np.ptp(crop)
    if span == 0:
        return np.zeros_like(crop)
    z = (crop - crop.min()) / span
    return 1 - np.exp(-np.float32(np.log(2)) * z / z.mean())


def prepare(directory, split="train", *, center=True, count=None):
    """Return float32 rows of 256 pixels in the paper's draw order.

    The full splits contain 200,000 training and 20,000 test patches.
    For smaller examples count takes a prefix of that split, preserving
    its original coordinates. Each source image is checked before use.
    """
    if split == "train":
        names, coords = sampling.train_images, sampling.train_coords
    elif split == "test":
        names, coords = sampling.test_images, sampling.test_coords
    else:
        raise ValueError("split must be 'train' or 'test'")
    if count is not None:
        if not isinstance(count, (int, np.integer)) or not 1 <= count <= len(coords):
            raise ValueError(f"count must be an integer in [1, {len(coords)}]")
        coords = coords[:count]

    checksums = _checksums()
    x = np.empty((len(coords), 256), dtype=np.float32)
    # Read one image at a time. Scatter patches back into the sampled order.
    for i in np.unique(coords[:, 0]):
        name = names[i]
        image = _image(Path(directory) / name, checksums[name])
        windows = np.lib.stride_tricks.sliding_window_view(image, (16, 16))
        indices = np.flatnonzero(coords[:, 0] == i)
        row, col = coords[indices, 1:].T
        x[indices] = windows[row, col].reshape(len(indices), 256)
    if center:
        x -= x.mean(axis=1, keepdims=True)
    return x


def _bank_digest(x):
    """Hash the original (n, 16, 16) .npy representation without writing a file."""
    array = np.ascontiguousarray(x.reshape(-1, 16, 16), dtype="<f4")
    header = io.BytesIO()
    fmt = np.lib.format
    fmt.write_array_header_1_0(header, fmt.header_data_from_array_1_0(array))
    digest = hashlib.sha256(header.getvalue())
    digest.update(array)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check an uncentered patch bank.")
    parser.add_argument("directory", type=Path, help="Directory of linear .iml files")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    args = parser.parse_args()
    reference = {
        "train": "8007b94b7478da82e3f581438d0467256bb86b1a8bdadbd1d79e072554b88a80",
        "test": "8a5461f5dd07c0361d524e23f27cc0ef2256279fd03804caebffab761d3353fa",
    }
    patches = prepare(args.directory, args.split, center=False)
    digest = _bank_digest(patches)
    print(f"{len(patches)} uncentered {args.split} patches, SHA-256 {digest}")
    if digest != reference[args.split]:
        raise SystemExit(
            "The image checksums passed but the patch bank differs. Check NumPy "
            "and platform differences in float32 exp before claiming a byte match."
        )
    print("Exact match with the uncentered bank used for the paper.")
