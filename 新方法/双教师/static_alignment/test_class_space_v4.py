#!/usr/bin/env python3
"""Minimal deterministic tests for the P0-v4 class-space helpers."""

import numpy as np

from audit_p1_arms_v4 import (
    BASE,
    BASE_BN,
    BF2BN,
    EXPECTED_BASE_BN,
    GFS57,
    base_mask,
    bf_to_bn,
)


def main() -> None:
    assert len(GFS57) == 57
    assert len(BASE) == 12
    assert set(BASE_BN.tolist()) == EXPECTED_BASE_BN
    assert len(set(BF2BN.tolist())) == 57

    base_first_ids = np.arange(12, dtype=np.int64)
    converted = bf_to_bn(base_first_ids)
    assert set(converted.tolist()) == EXPECTED_BASE_BN
    assert base_mask(converted).all()
    assert not base_mask(np.asarray([5, 7, 8, 10, 11, 13], dtype=np.int64)).any()

    # Same explicit RNG gives the same matched-random selection.
    population = np.arange(100, dtype=np.int64)
    first = np.random.RandomState(0).permutation(population)
    second = np.random.RandomState(0).permutation(population)
    assert np.array_equal(first, second)
    print("P0-v4 class-space and deterministic-RNG tests passed.")


if __name__ == "__main__":
    main()
