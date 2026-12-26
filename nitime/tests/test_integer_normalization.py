import numpy as np

from nitime.utils import minmax_norm


def test_integer_normalization():
    signal = np.array([-3, -2, -1, 1, 2, 3])
    folded = minmax_norm(signal, mode='folding', folding_edges=(-1, 1))
    np.testing.assert_allclose(folded, [1, 0.5, 0, 0, 0.5, 1])
    limits = np.array([-32768, 32767], dtype=np.int16)
    np.testing.assert_allclose(minmax_norm(limits), [0, 1])
