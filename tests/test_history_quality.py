"""Check history study bookkeeping on temporary synthetic block sets."""
import json

import numpy as np
import pytest

from benchmarks import history_quality as study
from scripts import replay_history as replay, summarize_history as audit


def test_pack_unpack_sets_and_reject_impossible_counts():
    dims = (2, 1, replay.BLOCKS, replay.LAYERS, replay.EXPERTS)
    sets = np.zeros(dims, dtype=bool)
    sets[0, ..., :8] = True
    sets[1, ..., :13] = True
    np.testing.assert_array_equal(replay.unpack(replay.pack(sets), 2, 1), sets)
    sets[1, 0, 0, 0] = False
    with pytest.raises(ValueError, match="distinct"):
        replay.unpack(replay.pack(sets), 2, 1)
    with pytest.raises(ValueError, match="geometry"):
        replay.unpack(replay.pack(sets), 1, 1)


def test_prior_only_and_early_votes_in_moving_mask():
    counts = replay.prior()
    initial = replay.rank_mask(counts, replay.stress.LAYOUT)
    profiles = study.settings(json.loads(study.DEV.read_text())["calibration"])
    native = np.zeros((8, replay.LAYERS, replay.EXPERTS), dtype=bool)
    native[:, :, 10:46] = True
    for name in ("fixed", "light", "moving", "matched", "fast"):
        configs = replay.schedules(*profiles[name])
        mask = replay.moving_mask(native, counts, configs)
        tail = native.copy()
        tail[3:] = np.roll(tail[3:], shift=137, axis=-1)
        changed = replay.moving_mask(tail, counts, configs)
        np.testing.assert_array_equal(mask[0], initial)
        np.testing.assert_array_equal(mask[:4], changed[:4])
        assert np.array_equal(mask, changed) == (name == "fixed")
        assert np.all(mask.sum(axis=2) == replay.stress.LAYOUT)


def test_summary_checks_archived_demands_against_observed_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "SPANS", 1)
    options = study.settings(json.loads(study.DEV.read_text())["calibration"])
    prior = replay.prior()
    hot = replay.rank_mask(prior, replay.stress.LAYOUT)
    shape = (1, replay.BLOCKS, replay.LAYERS, replay.EXPERTS)
    sets = np.zeros(shape, dtype=bool)
    sets[..., :32] = True
    archive = tmp_path / "sets.npz"
    packed = replay.pack([sets]*len(options))
    hashes = [[study.quality.digest(replay.moving_mask(
        sets[0], prior, replay.schedules(*config)).tobytes())] for config in options.values()]
    np.savez(archive, modes=list(options), votes=packed, demand=packed, mask_sha256=hashes)
    example = [{name: dict(cold_union=int((sets & ~hot).sum()), max_gate_tv=0.) for name in options}]
    rows = audit.check_sets(example, archive, options, prior, hot)
    assert rows["fixed"]["total"]["logical"] == rows["fixed"]["total"]["initial"]
    example[0]["light"]["cold_union"] += 1
    with pytest.raises(ValueError, match="GPU counters"):
        audit.check_sets(example, archive, options, prior, hot)
    example[0]["light"]["cold_union"] -= 1
    example[0]["light"]["max_gate_tv"] = .9
    with pytest.raises(ValueError, match="ceiling"):
        audit.check_sets(example, archive, options, prior, hot)
    hashes[0][0] = "0"*64
    np.savez(archive, modes=list(options), votes=packed, demand=packed, mask_sha256=hashes)
    with pytest.raises(ValueError, match="eligibility"):
        audit.check_sets(example, archive, options, prior, hot)


def test_paired_load_intervals_resample_whole_spans():
    keys = ("demands", "initial", "logical", "lru", "lfu", "offline")
    a, b = ([dict.fromkeys(keys, scale * n) for n in range(1, 14)] for scale in (3, 4))
    for result in audit.paired_loads(a, b).values():
        assert result["ci95"] == [.75, .75]
        assert result["ratio"] == .75
    with pytest.raises(ValueError):
        audit.paired_loads(a, b[:-1])
    b[-1]["lfu"] = 0
    with pytest.raises(ValueError):
        audit.paired_loads(a, b)


def test_reject_overlapping_schedule_and_repeated_ids(monkeypatch):
    spans = {"span_sha256_le_i64": [f"{i:064x}" for i in range(study.SPANS)]}
    audit.verify_starts(spans)
    monkeypatch.setattr(study, "START", 8192 + replay.LENGTH)
    with pytest.raises(ValueError, match="overlapping"):
        audit.verify_starts(spans)
    spans["span_sha256_le_i64"][-1] = spans["span_sha256_le_i64"][0]
    with pytest.raises(ValueError, match="identities"):
        audit.verify_starts(spans)
