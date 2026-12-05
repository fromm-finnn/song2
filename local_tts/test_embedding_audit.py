"""Pure cosine arithmetic; no model, private files, audio or torch imports."""
import unittest
from .embedding_audit import cosine


class CosineTests(unittest.TestCase):
    def test_known_vectors(self):
        self.assertEqual(cosine([1, 0], [1, 0]), 1)
        self.assertEqual(cosine([1, 0], [-1, 0]), -1)
        self.assertEqual(cosine([1, 0], [0, 1]), 0)
        self.assertAlmostEqual(cosine([3, 4], [6, 8]), 1)

    def test_invalid_vectors(self):
        for left, right in (([], []), ([0, 0], [1, 0]), ([1], [1, 2]), ([float('nan')], [1])):
            with self.assertRaises(ValueError):
                cosine(left, right)
