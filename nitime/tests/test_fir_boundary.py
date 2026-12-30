import numpy as np

from nitime.utils import fir_design_matrix


def test_fir_boundary():
    design = fir_design_matrix(np.array([1, 0, 1, -1]), 3)
    np.testing.assert_array_equal(design[:, :3], [[0, 0, 0], [0, 0, 0],
                                                  [0, 0, 0], [-1, 0, 0]])
    np.testing.assert_array_equal(design[:, 3:], [[1, 0, 0], [0, 1, 0],
                                                 [1, 0, 1], [0, 1, 0]])
