import numpy as np

from nitime.utils import rescale_arr


def test_rescale_integer_span():
    arr = np.array([-30000, 0, 30000], dtype=np.int16)
    np.testing.assert_allclose(rescale_arr(arr, 0, 1), [0, 0.5, 1])
