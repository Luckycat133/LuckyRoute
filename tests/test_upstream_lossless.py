"""Tests for upstream lossless PR pack verification."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from luckyroute import omlx_accel_0810 as acc
from scripts import verify_upstream_lossless as verify


def test_verify_kda_512_parity_real_gpu() -> None:
    res = verify.verify_kda_512_parity()
    assert res["passed"] is True
    assert set(res["cases"].keys()) == {"pre_ag_T1", "pre_ag_T4", "q8_T4", "q4_T4"}


def test_transform_kda_source_512_negative_anchors() -> None:
    assert acc._transform_kda_source_512("") is None
    assert acc._transform_kda_source_512("no anchors here") is None
    missing_step4 = verify._SYNTHETIC_KDA_SOURCE.replace("for (int j = 0; j < DK / 32; j++)", "for (int j = 0; j < 1; j++)")
    assert acc._transform_kda_source_512(missing_step4) is None


def test_verify_v41_non_nax_patches_and_idempotency() -> None:
    res = verify.verify_v41_non_nax_patches()
    assert res["passed"] is True
    assert res["patch_state"]["warm_depth"] == 7
    assert res["patch_state"]["verify_mma"] is True


def test_dynamic_rf_clamping_and_fallback() -> None:
    seen: list[float] = []

    class _Slots:
        def __init__(self, cap: int = 100) -> None:
            self.capacity, self.slot_of, self.misses = cap, {}, 0

    class _Plan:
        def __init__(self, capacity: int, count: int) -> None:
            self.capacity, self.count, self.floor = capacity, count, 0
            self.path, self.layers, self._fds = Path("."), {0: object()}, {}

        def bind(self, expert: object, prefix: str, capacity: Optional[int] = None):
            return expert, _Slots(capacity or self.capacity)

    fake_mod = types.SimpleNamespace(ExpertOffloadPlan=_Plan, _ExpertSlots=_Slots)
    orig_helpers, orig_routing = acc._load_plugin_helpers, acc.is_routing_enabled
    try:
        acc._load_plugin_helpers = lambda: (lambda *a, **kw: None, lambda p, arch, nl, ne, rf, fl: (seen.append(rf) or [64] * nl))
        acc.is_routing_enabled = lambda profile=None: True
        acc._install_v41_moe_offload(fake_mod)
        p_zero = _Plan(capacity=0, count=384); p_zero._lr_0810_resolved = False
        p_zero.bind(object(), "language_model.layers.0.ffn.experts")
        assert seen[-1] == 0.48
        p_over = _Plan(capacity=999, count=384); p_over._lr_0810_resolved = False
        p_over.bind(object(), "language_model.layers.0.ffn.experts")
        assert seen[-1] == 1.0
    finally:
        acc._load_plugin_helpers, acc.is_routing_enabled = orig_helpers, orig_routing


def test_benchmark_jsons_and_pr_pack_hygiene() -> None:
    bench = verify.verify_benchmark_jsons()
    assert bench["passed"] is True and bench["count"] == 12
    hygiene = verify.verify_pr_pack_hygiene()
    assert hygiene["passed"] is True and hygiene["missing_jsons"] == []
    pack_text = (_REPO_ROOT / "docs" / "UPSTREAM_PR_PACK.md").read_text(encoding="utf-8")
    for section in ("PR-A", "PR-B", "PR-C"):
        assert section in pack_text


def test_cli_main_json(capsys) -> None:
    rc = verify.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_passed"] is True
