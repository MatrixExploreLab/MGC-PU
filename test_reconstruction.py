import unittest
import numpy as np
from reconstruction import HALO, partition_slices, align_and_merge_patches, evaluate

class ReconstructionTest(unittest.TestCase):
    def test_offsets_and_feathering(self):
        for size, halo in HALO.items():
            with self.subTest(size=size):
                axis = np.linspace(-3, 3, size, dtype=np.float32)
                phase = axis[:, None] + axis[None, :]
                patches = [phase[r] + c for r, c in zip(partition_slices(size, halo), [0, 7, -12, 20])]
                pred = align_and_merge_patches(patches, halo, size)
                np.testing.assert_allclose(pred, phase, atol=1e-5)
                self.assertEqual(pred.shape, (size, size))

    def test_evaluation_alignment(self):
        gt = np.arange(16).reshape(4, 4).astype(np.float32)
        aligned, offset, rmse = evaluate(gt + 7, gt)
        self.assertAlmostEqual(offset, -7)
        self.assertAlmostEqual(rmse, 0)
        np.testing.assert_array_equal(aligned, gt)
