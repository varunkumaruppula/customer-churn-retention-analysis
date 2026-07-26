# Leakage Audit

## Purpose

This document explicitly records the reasoning behind our train/validation/test
splitting strategy for the churn prediction model, specifically addressing
whether time-aware (rolling-origin, out-of-time) validation was required, and
why it was not used.

## Background: why time-aware validation matters, in general

In many real-world churn or forecasting problems, features are derived from
historical rolling windows (e.g., "number of support tickets in the trailing
14 days," "average spend over the last 3 months"). If such a dataset is split
using a standard random train/test split, information from a customer's
*future* behavior can leak into the training set in subtle ways -- for
example, a feature computed using data from August could appear in a training
row that's meant to represent a June snapshot, giving the model implicit
access to information it would not have had at real prediction time. This
is a serious, well-documented failure mode, and it's why rolling-origin or
out-of-time (OOT) validation is standard practice whenever data has this
structure.

## Audit finding: this dataset has no temporal structure to leak

The IBM Telco Customer Churn dataset used in this project is a **single,
static snapshot**: one row per customer, with no per-row timestamp and no
features derived from rolling time windows. `tenure` is a customer's total
elapsed time with the company as of the snapshot date, not a rolling feature
computed from a window of raw event data. There is no equivalent of "support
tickets in the trailing 14 days" anywhere in this dataset.

**Verified directly:** every column in this dataset was checked against the
original raw CSV (see `feature_table` construction in `build_feature_table.py`)
and confirmed to be either a static customer attribute (gender, contract
type, tenure as of the snapshot) or a billing aggregate that does not depend
on a rolling window relative to a prediction date.

## Conclusion

Because there is no temporal ordering to preserve and no rolling-window
features that could leak future information into training, a **stratified
random train/validation/test split (60/20/20, stratified on `Churn`)** is
the correct, honest choice for this dataset -- not a shortcut taken in place
of proper time-aware validation, but the appropriate technique given this
specific data's actual structure.

If this project were extended to a dataset with genuine event-level,
timestamped customer activity (e.g., raw transaction logs with dates), the
correct approach would shift to a rolling-origin split: train on an early
time window, validate on the immediately following window, and test on a
final held-out window further in the future -- explicitly preventing any
row's features from being computed using data that occurred after that row's
labeled outcome.

## Note on the uplift modeling extension

The Hillstrom MineThatData dataset used in the causal inference / uplift
modeling phase of this project is similarly a static experimental dataset
(one row per customer, capturing pre-treatment characteristics and a single
post-treatment outcome from a fixed-duration campaign) rather than a
time-series log. The same reasoning applies: a standard train/test split
(stratified on treatment assignment) was the appropriate choice, and no
time-aware splitting was required.