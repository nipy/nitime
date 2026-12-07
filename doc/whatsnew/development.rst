
============================
 Release notes: development
============================

These are the development release notes. As features are added to nitime and
fixes are made, this is the place to document the broad overview of these
features and fixes, so that they can be included in the release notes for the
next version. 

Granger causality
=================

The bivariate model uses centered autocovariances with a common sample-count
denominator. This avoids indefinite innovation covariance estimates caused by
lag-dependent normalization. Automatic order selection rejects invalid fits
and respects the maximum model order.
