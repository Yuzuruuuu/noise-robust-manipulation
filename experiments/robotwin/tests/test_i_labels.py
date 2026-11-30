import unittest
import numpy as np
from experiments.robotwin.scripts.i_labels import mask_box


class LabelGeometry(unittest.TestCase):
    def test_empty_and_occluded(self):
        box, valid, area = mask_box(np.zeros((224, 224), bool))
        self.assertFalse(valid)
        self.assertEqual(area, 0)
        np.testing.assert_array_equal(box, np.zeros(4))

    def test_half_open_edge_single_pixel(self):
        mask = np.zeros((224, 224), bool)
        mask[-1, -1] = True
        box, valid, area = mask_box(mask)
        self.assertTrue(valid)
        self.assertEqual(area, 1)
        np.testing.assert_allclose(box, [223/224, 223/224, 1, 1])

    def test_disjoint_components_union_and_resize(self):
        mask = np.zeros((448, 448), bool)
        mask[20:40, 10:30] = True
        mask[100:120, 200:224] = True
        box, valid, area = mask_box(mask)
        self.assertTrue(valid)
        self.assertEqual(area, 220)
        np.testing.assert_allclose(box, [5/224, 10/224, 112/224, 60/224])


if __name__ == '__main__':
    unittest.main()
