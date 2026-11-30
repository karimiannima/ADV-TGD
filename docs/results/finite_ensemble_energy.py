"""Score one finite distribution of RGB8 image patches. Requires only NumPy.

Usage: python finite_ensemble_energy.py --self-test
Import: finite_energy(draws, target); shapes are (K, H, W, 3), (H, W, 3).
Returns the score in normalized RGB RMS units (lower is better).
"""
import argparse
import math
import numpy as np


def finite_energy(draws, target):
    """Equal weights, including self-pairs. K=1 is ordinary RMS distance."""
    frames = np.asarray(draws)
    truth = np.asarray(target)
    if frames.dtype != np.uint8 or truth.dtype != np.uint8:
        raise TypeError("pass returned RGB8 images, not signed or floating-point values")
    if (truth.ndim != 3 or truth.shape[-1] != 3 or not truth.size or frames.ndim != 4
            or frames.shape[0] < 1 or frames.shape[1:] != truth.shape):
        raise ValueError("expected K >= 1 draws matching one nonempty H x W x 3 target")
    scale = 255.0 * math.sqrt(truth.size)
    def distance(a, b):
        delta = np.subtract(a, b, dtype=np.float64).ravel()
        return math.sqrt(float(np.dot(delta, delta))) / scale
    k = len(frames)
    accuracy = math.fsum(distance(x, truth) for x in frames) / k
    # Each unordered distinct-index pair appears twice in the double sum.
    dispersion = math.fsum(distance(frames[i], frames[j])
                           for i in range(k) for j in range(i)) / (k*k)
    return accuracy - dispersion


def self_test():
    a = np.zeros((5, 3, 3), dtype=np.uint8)
    b = np.full_like(a, 255)
    cases = [
        ([a], a, 0.), ([b], a, 1.), ([a, b], a, .25),
        ([b, a], b, .25), ([a, b, a, b], a, .25), ([b, b, b, a], a, .5625),
    ]
    for draws, truth, expected in cases:
        np.testing.assert_allclose(finite_energy(draws, truth), expected, rtol=0, atol=1e-14)
    for bad in (np.array([a], dtype=np.float32), np.empty((0, *a.shape), np.uint8), a[None, :, :1]):
        try:
            finite_energy(bad, a)
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid dtype or geometry accepted")
    print("PASS: finite point, balanced/unbalanced mixture, replication, and invalid inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()
