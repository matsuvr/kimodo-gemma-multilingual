"""Small deterministic tests; run with python -m unittest."""
import unittest

import numpy as np

from inference import PARENTS, posed_joints, schedule


class InferenceTests(unittest.TestCase):
    def test_schedule(self):
        t, alpha = schedule(100)
        self.assertEqual((t[0], t[-1]), (0, 999))
        self.assertTrue((np.diff(t) > 0).all())
        self.assertTrue((np.diff(alpha) < 0).all())
        self.assertTrue((alpha > 0).all())

    def test_identity_rotation(self):
        ref = np.arange(90, dtype=np.float32).reshape(30, 3) / 100
        pose = np.zeros((2, 187), np.float32)
        pose[:, :3] = ref[0]
        pose[:, 3:183] = np.tile([1, 0, 0, 0, 1, 0], 30)
        result = posed_joints(pose, ref)
        np.testing.assert_allclose(result, np.broadcast_to(ref, result.shape), atol=1e-7)
        self.assertEqual(len(PARENTS), 30)


if __name__ == "__main__":
    unittest.main()
