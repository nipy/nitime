import numpy as np

from nitime.algorithms.spectral import freq_response


def test_filter_response_grid():
    for size in (8, 9):
        freq, response = freq_response([0.5, 0.5], n_freqs=size)
        expected = 2 * np.pi * np.fft.rfftfreq(size)
        np.testing.assert_allclose(freq, expected)
        np.testing.assert_allclose(response, (1 + np.exp(-1j * expected)) / 2,
                                   atol=1e-14)
