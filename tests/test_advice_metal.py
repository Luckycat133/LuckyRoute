"""Recheck the small Metal verification and timing archive without a device."""
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import check_advice_metal as check


def test_permutation_and_gate_fingerprints():
    doc = json.loads(check.REPORT.read_text())
    base = json.loads(check.dispatch.REPORT.read_text())
    assert doc["capture_sha256"] == base["sources"][:3]
    assert doc["device"] == base["device"] and doc["mlx"] == base["mlx"]
    summary = check.summarize(doc)
    assert len(summary["conditions"]) == 12 and summary["calls"] == 28800
    counts = Counter(tuple(row[:4]) for row in doc["records"])
    assert len(counts) == 24 and set(counts.values()) == {15}
    for offset in range(0, len(doc["records"]), 2):
        a, b = doc["records"][offset:offset+2]
        assert a[:3] == b[:3] and a[3] != b[3]


def test_validation_and_direction():
    doc = json.loads(check.REPORT.read_text())
    for row in doc["records"]:
        row[4] = [40000, 60000] if row[3] == 0 else [60000, 40000]
    for summary in check.summarize(doc)["conditions"]:
        assert summary["paired_change_us"]["median"] == .5
        assert summary["paired_ratio"]["median"] == 1.5
    for updates in (dict(ordered_ids=False), dict(peak_mlx_bytes=50_000_000),
                    dict(bitwise_weights=False), dict(records=doc["records"][1:])):
        with pytest.raises(ValueError):
            check.summarize(dict(doc, **updates))
    edited = deepcopy(doc)
    edited["records"][1][-1][0] = -1
    with pytest.raises(ValueError):
        check.summarize(edited)


def test_prior_count_and_purchase_are_different():
    table = np.zeros(96, dtype="f")
    # The second occurrence triggers a purchase. Position 3 sees a paid ID.
    table[((1*3+1)*4):((1*3+2)*4)] = 1.
    hot = np.array([True, False], dtype=bool)
    scores = np.array([[.5, 1.]]*3, dtype="f")
    answer = check.oracle(scores, np.zeros(2, "f"), hot, [1., 1., 2.], table, 1, 1)
    np.testing.assert_array_equal(answer.ravel(), [0, 1, 1])
    np.testing.assert_array_equal(check.oracle(scores[:1], np.zeros(2, "f"), hot,
                                              [1., 1., 2.], table, 1, 1), answer[:1])
