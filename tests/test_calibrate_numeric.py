import numpy as np
import pytest
from scripts.calibrate_numeric import EXPERTS, LAYERS, MAX_WIDTH, TOP_K, record, table_view


def _blank():
    return np.zeros((LAYERS, 2 * EXPERTS + MAX_WIDTH), dtype=np.int64)


def test_record_and_table_view_hand_computed():
    counts = _blank()
    ids = np.array([[1, 2, 3, 4, 5, 6], [1, 7, 8, 9, 10, 11]], dtype=np.int64)
    for lid in range(LAYERS):
        record(counts, lid, ids)
        record(counts, lid, ids[:1])
    tokens, blocks, widths = table_view(counts)
    assert widths.tolist() == [1, 1] + [0] * (MAX_WIDTH - 2)
    assert tokens[0, 1] == 3 and blocks[0, 1] == 2
    assert tokens[0, 11] == blocks[0, 11] == 1
    assert tokens.sum(axis=1).tolist() == [TOP_K * 3] * LAYERS
    assert blocks.sum(axis=1).tolist() == [11 + TOP_K] * LAYERS


def test_no_sync_for_width_over_max_or_empty():
    class NoSync:
        ndim, shape = 2, (MAX_WIDTH + 1, TOP_K)
        def __array__(self, *a, **kw):
            raise AssertionError("unexpected sync")
    counts = _blank()
    record(counts, 0, NoSync())
    record(counts, 0, np.zeros((0, TOP_K), dtype=np.int64))
    assert not counts.any()


@pytest.mark.parametrize("lid,ids", [
    (-1, np.zeros((1, TOP_K), dtype=np.int64)),
    (LAYERS, np.zeros((1, TOP_K), dtype=np.int64)),
    (0, np.zeros((1, TOP_K - 1), dtype=np.int64)),
    (0, np.arange(TOP_K, dtype=np.int64)),
    (0, np.array([[0, 0, 1, 2, 3, 4]], dtype=np.int64)),
    (0, np.array([[-1, 1, 2, 3, 4, 5]], dtype=np.int64)),
    (0, np.array([[EXPERTS, 1, 2, 3, 4, 5]], dtype=np.int64)),
    (0, np.array([[0.0, 1, 2, 3, 4, 5]])),
])
def test_record_rejects_invalid_inputs(lid, ids):
    with pytest.raises(ValueError):
        record(_blank(), lid, ids)


def test_table_view_rejects_partial_shape_dtype_and_empty():
    with pytest.raises(ValueError):
        table_view(np.zeros((LAYERS - 1, 2 * EXPERTS + MAX_WIDTH), dtype=np.int64))
    with pytest.raises(ValueError):
        table_view(_blank().astype(np.int32))
    with pytest.raises(ValueError):
        table_view(_blank())
    counts = _blank()
    ids = np.arange(TOP_K, dtype=np.int64)[None, :]
    for lid in range(LAYERS - 1):
        record(counts, lid, ids)
    with pytest.raises(ValueError):
        table_view(counts)


def test_pilot_response_callback_uses_measured_prompt_api():
    from scripts.calibrate_numeric import _completed
    assert _completed(None, "private response", "length") == {"finished": True}
    assert _completed(None, "private response", "stop") == {"finished": True}
    assert _completed(None, "private response", "") == {"finished": False}
