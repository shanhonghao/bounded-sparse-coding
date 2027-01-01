"""No photographs or network access are required for these tests."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import data
import sampling


def npy_digest(array):
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


class PatchTests(unittest.TestCase):
    def test_supplement_split_and_draws(self):
        train, test = set(sampling.train_images), set(sampling.test_images)
        self.assertEqual((len(train), len(test)), (100, 10))
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(train | test, set(data._checksums()))
        self.assertEqual(
            npy_digest(sampling.train_coords.astype("<i8")),
            "b351e6b9427fd8ebede2fb79af87788d7f92c5fd233720788dde42f28f987d3c",
        )
        self.assertEqual(
            npy_digest(sampling.test_coords.astype("<i8")),
            "d5b5822a3e762220da27fe96167e6cc80f513b1525a3998bad519753e6f556db",
        )

    def test_decode_crop_scale_and_cone(self):
        # A high border must disappear. The three equally spaced intensities
        # in the crop map to 0, 1/2 and 3/4. The largest exceeds signed int16.
        raw = np.full((1024, 1536), 65535, dtype=">u2")
        raw[2:-2, 2:-2] = 25000
        raw[2, 2:4] = [1000, 49000]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.iml"
            path.write_bytes(raw.tobytes())
            digest = hashlib.sha256(raw).hexdigest()
            crop = data._image(path, digest)
            self.assertEqual(crop.shape, (1020, 1532))
            self.assertEqual(crop.dtype, np.float32)
            np.testing.assert_allclose(crop[0, :3], [0.0, 0.75, 0.5], atol=1e-6)
            with self.assertRaisesRegex(ValueError, "differs"):
                data._image(path, "wrong")

    def test_order_prefix_centering_and_bank_format(self):
        coords = np.array([[1, 1, 2], [0, 0, 0], [1, 1, 2]])
        a = np.arange(18 * 19, dtype=np.float32).reshape(18, 19)
        b = -a
        images = dict(zip(sampling.test_images[:2], (a, b)))
        expected = np.stack([b[1:17, 2:18], a[:16, :16], b[1:17, 2:18]])
        with patch.object(sampling, "test_coords", coords), patch.object(
            data, "_image", side_effect=lambda path, digest: images[path.name]
        ):
            x = data.prepare(".", "test", center=False)
            y = data.prepare(".", "test", count=2)
        np.testing.assert_array_equal(x, expected.reshape(3, 256))
        np.testing.assert_array_equal(y, x[:2] - x[:2].mean(axis=1, keepdims=True))
        self.assertEqual(data._bank_digest(x), npy_digest(expected.astype("<f4")))

    def test_invalid_selection(self):
        with self.assertRaises(ValueError):
            data.prepare(".", split="testing")
        for count in (0, -1, 20_001, 1.5):
            with self.assertRaises(ValueError):
                data.prepare(".", "test", count=count)
