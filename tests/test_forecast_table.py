import numpy as np
import pytest

from luckyroute import forecast_table as ft
from scripts import audit_lookahead as audit


def test_context_index_covers_every_cell_and_clips_votes():
    votes, margin, flags = [q.reshape(2, -1) for q in np.meshgrid(
        [1, 2, 8], [-80, *ft.MARGINS], range(8), indexing="ij")]
    margin = margin.astype(np.int8)
    bits = [(flags & b) != 0 for b in [4, 2, 1]]
    cells = ft.features(votes, margin, *bits)
    assert cells.max() == 335
    assert sorted(cells.ravel()) == list(range(ft.N_CELLS))
    assert np.array_equal(cells % 8, flags)
    with pytest.raises(ValueError):
        ft.features(-votes, margin, *bits)


def test_pooling_is_calibrated_only_on_offers():
    c = np.array([[3, 4, 3], [3, 3, 14]])
    mask = np.array([[True, True, False], [True, True, True]])
    h = np.array([[True, False, False], [False, True, False]])
    v = ft.fit(c, mask, h)
    h[~mask] = True
    np.testing.assert_array_equal(ft.fit(c, mask, h), v)
    pooled = 3/6
    layer = (1 + 16*pooled)/18
    context = (2 + 16*pooled)/19
    assert v[0, 3] == pytest.approx((1 + 8*(layer+context))/17)
    assert np.all(v[:, 16:] == .5)
    assert v.shape == (2, ft.N_CELLS) and v.dtype == np.float32
    for invalid in (-1, ft.N_CELLS):
        with pytest.raises(ValueError):
            ft.fit(np.full_like(c, invalid), mask, h)


def test_test_labels_cannot_modify_predictions_up_to_target():
    rng = np.random.default_rng(423)
    shape = (5, 8, 4, 14)
    demand = rng.uniform(size=shape) < .1
    fixed = rng.uniform(size=shape[2:]) < .75
    votes = rng.integers(0, 4, size=(5, 8, 3, 14), dtype=np.uint8)
    margin = rng.integers(-127, 127, size=votes.shape, dtype=np.int8)

    def forecast(a):
        before = np.stack([audit.replay.pf.lfu_residents(x, fixed) for x in a])
        return audit.contextual(a, fixed, votes, margin, before, 2)[0]

    ref = forecast(demand)
    demand[2, 4, 2:] = False
    demand[2, 5:] = False
    demand[3:] = False
    after = forecast(demand)
    np.testing.assert_array_equal(ref[2, :4], after[2, :4])
    np.testing.assert_array_equal(ref[2, 4, :2], after[2, 4, :2])


def test_accounting_losses_exhaustive_including_empty_layers_and_strict_tie():
    base = np.array([[1, 0, 4, 1, 1, 2], [0, 1, 0, 0, 1, 0]])
    offered = np.array([[0, 1, 1, 1, 2], [1, 0, 0, 1, 0]])
    scores = np.broadcast_to([.8, .5], (*offered.shape, 2))
    hits = np.zeros(scores.shape, bool)
    hits[0, 2, 1] = hits[0, 3, 0] = hits[0, 4, :] = True
    hits[1, 0, 0] = hits[1, 3, 0] = True
    counts = audit.attribute(base, offered, scores, hits, 0, .5)
    assert counts == dict(no_lead=1, capacity=2, missing_offer=1, rank=1,
                          threshold=2, credit=4, covered=0, wasted=0)
    unbounded = audit.attribute(base, offered, scores, hits, None, .5)
    assert unbounded["covered"] == 4 and unbounded["wasted"] == 6
    assert unbounded["credit"] == 0
    with pytest.raises(ValueError):
        audit.attribute(base, offered * 0, scores, hits, 5, None)

