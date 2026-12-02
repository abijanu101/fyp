"""The clustering viewer's colour matching: a group keeps its colour from window to window."""

import unittest

from scripts.data_visualization.cluster_viewer import PALETTE, stable_colours


class TestStableColours(unittest.TestCase):
    def test_a_group_keeps_its_colour_when_its_id_changes(self):
        w0 = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
        w1 = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}            # same groups, ids swapped by the clustering
        c = stable_colours([w0, w1])
        self.assertEqual(c[0][1], c[1][1])
        self.assertEqual(c[0][4], c[1][4])
        self.assertNotEqual(c[1][1], c[1][4])

    def test_singletons_and_noise_are_alone(self):
        c = stable_colours([{1: 0, 2: 0, 3: 1, 4: -1}])[0]
        self.assertGreaterEqual(c[1], 0)
        self.assertEqual(c[3], -1)                     # a group of one
        self.assertEqual(c[4], -1)                     # HDBSCAN noise

    def test_two_groups_never_share_a_colour(self):
        # both new groups were mostly in the same old group: only one can inherit its colour
        w0 = {1: 0, 2: 0, 3: 0, 4: 0}
        w1 = {1: 0, 2: 0, 3: 1, 4: 1}
        c = stable_colours([w0, w1])[1]
        self.assertNotEqual(c[1], c[3])

    def test_many_groups_stay_in_the_palette(self):
        w = {i: i // 2 for i in range(2 * (len(PALETTE) + 3))}
        c = stable_colours([w])[0]
        self.assertTrue(all(0 <= k < len(PALETTE) for k in c.values()))

    def test_empty_window_keeps_the_memory(self):
        c = stable_colours([{1: 0, 2: 0}, {}, {1: 5, 2: 5}])
        self.assertEqual(c[0][1], c[2][1])


if __name__ == "__main__":
    unittest.main()
