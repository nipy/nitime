import numpy as np

from nitime.algorithms.spectral import multi_taper_csd, multi_taper_psd


def test_multitaper_frequency_grid():
    signals = np.arange(64.0).reshape(2, 32)
    for nfft in (32, 33):
        expected = np.arange(nfft // 2 + 1) * 66.0 / nfft
        f, psd, _ = multi_taper_psd(signals, Fs=66, NFFT=nfft, jackknife=False)
        g, csd = multi_taper_csd(signals, Fs=66, NFFT=nfft)
        np.testing.assert_allclose(f, expected)
        np.testing.assert_allclose(g, expected)
        assert psd.shape[-1] == csd.shape[-1] == len(expected)
