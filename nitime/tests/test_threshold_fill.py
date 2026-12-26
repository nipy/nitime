import numpy as np

from nitime.utils import thresholded_arr


def test_threshold_fill():
    data = np.array([-2, 1, 3], dtype=np.int16)
    np.testing.assert_allclose(thresholded_arr(data), [np.nan, 1, 3])
    np.testing.assert_array_equal(thresholded_arr(data, fill_val=-1), [-1, 1, 3])
