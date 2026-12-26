import numpy as np

from nitime.algorithms.correlation import seed_corrcoef


def test_seed_correlation_scale():
    for scale in (1e10, 1e-15):
        seed = np.array([-scale, scale], dtype=np.float32)
        targets = np.stack([seed, -seed])
        np.testing.assert_allclose(seed_corrcoef(seed, targets), [1, -1], rtol=1e-6)
