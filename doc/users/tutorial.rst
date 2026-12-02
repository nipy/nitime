.. _tutorial:

=========
 Tutorial
=========

This tutorial demonstrates how to create and analyze a simple time series in
Nitime. See :ref:`examples` for more advanced usage.

Creating a time series
----------------------

Pass one row of samples per channel and specify the sampling rate in hertz.

>>> import nitime.timeseries as ts
>>> t1 = ts.TimeSeries([[1, 2, 3], [3, 6, 8]], sampling_rate=0.5)

A sampling rate of 0.5 Hz gives a sampling interval of two seconds.

>>> t1.sampling_rate
0.5 Hz
>>> t1.sampling_interval
2.0 s
>>> t1.time
UniformTime([0., 2., 4.], time_unit='s')

Analyzing the channels
----------------------

The correlation analyzer returns a coefficient for each pair of channels.

>>> import nitime.analysis as nta
>>> c = nta.CorrelationAnalyzer(t1)
>>> c.corrcoef.round(6).tolist()
[[1.0, 0.993399], [0.993399, 1.0]]

The cross-correlation result is itself a time series. Select channels by their
row indices to get the cross-correlation values for a single pair.

>>> x = c.xcorr
>>> x.time
UniformTime([-6., -4., -2.,  0.,  2.], time_unit='s')
>>> x.data[0, 1].tolist()
[8.0, 22.0, 39.0, 24.0, 9.0]
