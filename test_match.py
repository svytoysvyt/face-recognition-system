from recognize import match
import unittest


class Matching(unittest.TestCase):
    def test_scale_invariance(self):
        self.assertEqual(match([0, 3], [[1, 0], [0, 2]], ["a", "b"]), ("b", 0))

    def test_boundary(self):
        self.assertEqual(match([0, 1], [[1, 0]], ["a"], 1)[0], "a")
        self.assertEqual(match([0, 1], [[1, 0]], ["a"])[0], "Unknown")

    def test_zero(self):
        with self.assertRaises(ValueError):
            match([0, 0], [[1, 0]], ["a"])
