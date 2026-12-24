"""Paired differences are always computed on patient means."""
import numpy as np


def exact_p(delta):
    """Two-sided sign-flip test of the paired mean under sign symmetry."""
    # Enumerate all 2^20 sign assignments including the observed assignment.
    sums = np.zeros(1)
    for value in delta:
        sums = np.concatenate((sums+value,sums-value))
    return np.mean(abs(sums) >= abs(sum(delta))-1e-12)


def paired(delta, metric):
    # Bootstrap paired patient differences, never individual voxels or seeds.
    draws = np.random.default_rng(42).choice(delta,(20000,len(delta)))
    low, high = np.percentile(draws.mean(axis=1),[2.5,97.5])
    # Count improvements using the preferred direction of each metric.
    wins = delta>0 if metric in ('psnr','ssim') else delta<0
    return dict(n=len(delta),difference=delta.mean(),low=low,high=high,improved=int(wins.sum()))
