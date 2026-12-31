from types import SimpleNamespace as NS

import numpy as np
import pytest

from luckyroute import rejection_audit as audit
from scripts import capture_suffix_calls as capture


def test_later_payment_by_a_rejected_draft_can_affect_the_last_retained_row():
    native = np.array([[[0]], [[0]], [[0]]])
    proposed = np.array([[[1]], [[1]], [[0]]])
    info = audit.compare(native, proposed, proposed, 2)
    assert info["changed_positions"] == 2 and info["changed_last_layers"] == 1
    assert info["changed_by_layer"] == [2]
    assert audit.compare(native, proposed, proposed, 3)["changed_positions"] == 0
    with pytest.raises(ValueError):
        audit.compare(native, proposed, native, 2)
    with pytest.raises(ValueError):
        audit.compare(native, proposed, proposed, 0)


@pytest.mark.parametrize("scope", ["all", "prefix"])
def test_reconstruction_agrees_with_independent_dense_key_ranking(scope):
    rng = np.random.default_rng(673)
    for w, layers, n, k in [(1, 3, 9, 2), (3, 6, 10, 4), (8, 40, 384, 6)]:
        for delta in (0., .5, .41):
            z = rng.integers(-8, 9, (w, layers, n)).astype(np.float32)/4
            hot = rng.uniform(size=(layers, n)) < .5
            hot[:, :k] = True
            ids = [capture.rank(z[:, i], hot[i].astype(int)-1, k, delta) for i in range(layers)]
            native, first = (np.stack(a, axis=1) for a in zip(*ids))
            result = audit.recover(native, first, scope)
            for i in range(layers):
                proposed = [set(np.argsort(-(row-np.float32(delta)*~hot[i]), kind="stable")[:k])
                            for row in z[:, i]]
                for t in range(w):
                    limit = t+1 if scope == "prefix" else w
                    seen = set.union(*proposed[:limit])
                    order = sorted(range(n), key=lambda e: (-float(z[t, i, e]), e))
                    wanted = [e for e in order if e in proposed[t] or e in order[:k] and e in seen][:k]
                    assert result[t, i].tolist() == wanted
            if scope == "prefix":
                for t in range(1, w+1):
                    assert np.array_equal(audit.recover(native[:t], first[:t], scope), result[:t])


def test_only_verifier_gates_are_recorded_and_failed_cycles_roll_back(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "LAYERS", 2)
    monkeypatch.setattr(capture, "EXPERTS", 9)
    monkeypatch.setattr(capture, "K", 2)
    obs = capture.Observer(tmp_path)
    values = np.arange(9, dtype=np.float32)
    slots = np.arange(9, dtype=np.int32)
    output = np.array([[8, 7]]*3, dtype=np.uint32), object()
    stats = NS(accepts=0, copy_accepted=0, cycles=0, rejects=0)
    state = NS(stats=stats, live_depth=None)
    cache = NS(position=92)
    cache.size = lambda: cache.position
    batch = NS(prompt_cache=[cache])
    gate = obs.gate(lambda *a: output, np)

    @obs.backbone
    def call(model, inputs, cache, **options):
        for layer in range(2):
            assert gate(layer, inputs, values*0, slots >= 0, 2, 1., slot_table=slots) is output

    @obs.cycle
    def launch(batch, state, fail=False):
        if fail:
            raise RuntimeError("unavailable")
        prompt = np.empty((1, 900, 9))
        call(None, prompt, None)
        call(None, np.broadcast_to(values, (1, 3, 9)), None, n_confirmed=1)
        cache.position += 2
        stats.cycles += 1
        stats.copy_accepted += 1
        stats.rejects += 1
        return output

    with pytest.raises(RuntimeError):
        launch(batch, state, fail=True)
    assert launch(batch, state) is output
    meta, rows = capture.cycles(tmp_path)
    assert meta == [dict(kept=2, reject=1, step=0, advance=2, calls=[3], sized=False)]
    assert rows.shape == (3, 3, 2, 2) and rows.dtype == np.uint16
    assert not audit.compare(*rows, 2)["changed_positions"]


def test_archive_counters_boundaries_and_live_profile_are_verified(tmp_path):
    import json
    from pathlib import Path
    from scripts import audit_suffix_calls as cli

    manifest, prompts, _ = capture.suite.build_plan()
    manifest.pop("rounds")
    manifest.pop("order")
    manifest["items"] = manifest["items"][:2]
    files = {p.name: capture.numeric.digest(p.read_bytes()) for p in
             (Path(capture.__file__), Path(capture.suite.__file__))}
    files.update({"batch_generator.py": "1"*64, "mtp.py": "2"*64})
    records = [dict(kept=1, reject=0, step=0, advance=1, calls=[1], sized=False),
               dict(kept=2, reject=1, step=0, advance=2, calls=[4], sized=False)]
    requests = [dict(mtp_cycles=1, mtp_tokens=i+2, completion_tokens=i+2, measured=p.measured)
                for i, p in enumerate(prompts[:2])]
    info = dict(runtime=manifest, observer=files, cycles=records, requests=requests, pilot=True,
                profile=capture.ARM, profile_verified=True)
    ids = np.broadcast_to(np.arange(6, dtype=np.uint16), (3, 5, 40, 6)).copy()
    path = tmp_path/"trial.npz"

    def summary():
        np.savez(path, info=json.dumps(info), shortlists=ids)
        return cli.summarize(path, pilot=True)["total"]

    assert summary()["checked_layer_rows"] == 160
    records[1]["advance"] = 1
    with pytest.raises(ValueError):
        summary()
    records[1]["advance"] = 2
    files["capture_suffix_calls.py"] = "1"*64
    with pytest.raises(ValueError):
        summary()

