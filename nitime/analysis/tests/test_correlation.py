import numpy as np
import numpy.testing as npt
from scipy.signal import correlate, correlation_lags

import nitime.timeseries as ts
import nitime.analysis as nta


def test_SeedCorrelationAnalyzer():

    targ = ts.TimeSeries(np.random.rand(10, 10), sampling_interval=1)

    # Test single source case
    seed = ts.TimeSeries(np.random.rand(10), sampling_interval=1)
    corr = nta.SeedCorrelationAnalyzer(seed, targ)
    our_coef_array = corr.corrcoef
    np_coef_array = np.array([np.corrcoef(seed.data, a)[0, 1] for a in targ.data])

    npt.assert_array_almost_equal(our_coef_array, np_coef_array)

    # Test multiple sources
    seed = ts.TimeSeries(np.random.rand(2, 10), sampling_interval=1)
    corr = nta.SeedCorrelationAnalyzer(seed, targ)
    our_coef_array = corr.corrcoef
    for source in [0, 1]:
        np_coef_array = np.array(
            [np.corrcoef(seed.data[source], a)[0, 1] for a in targ.data])
        npt.assert_array_almost_equal(our_coef_array[source], np_coef_array)


def test_CorrelationAnalyzer_xcorr_lags():
    # y is x delayed by 3 samples, with an even and an odd number of samples
    for n in (16, 17):
        data = np.zeros((2, n))
        data[0, 5] = 1
        data[1, 8] = 1
        C = nta.CorrelationAnalyzer(ts.TimeSeries(data, sampling_interval=2.))
        lags = correlation_lags(n, n) * 2.
        npt.assert_array_equal(C.xcorr.time, ts.TimeArray(lags))
        peak = np.argmax(C.xcorr.data[1, 0])
        npt.assert_equal(lags[peak], -6.)
        npt.assert_array_equal(C.xcorr.data[0, 1],
                               correlate(data[0], data[1]))


def test_CorrelationAnalyzer_xcorr_norm_zero_lag():
    data = np.random.default_rng(0).normal(size=(2, 64))
    C = nta.CorrelationAnalyzer(ts.TimeSeries(data, sampling_interval=1))
    zero = C.xcorr_norm.time == 0
    npt.assert_allclose(C.xcorr_norm.data[0, 0, zero], 1)
    npt.assert_allclose(C.xcorr_norm.data[0, 1, zero],
                        np.corrcoef(data)[0, 1])
    # The whole function is scipy's result divided by its zero-lag value
    full = correlate(data[0], data[1])
    npt.assert_allclose(C.xcorr_norm.data[0, 1],
                        full / np.dot(data[0], data[1]) *
                        np.corrcoef(data)[0, 1])
