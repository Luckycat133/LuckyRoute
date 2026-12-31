"""CPU-only tests for scripts/audit_staging_transfer.py."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from scripts import audit_staging_transfer as ast


def _load_real_audit_and_layers() -> tuple[dict, dict]:
    audit_data = json.loads(ast.DEFAULT_AUDIT.read_text(encoding="utf-8"))
    layers_data = json.loads(ast.DEFAULT_LAYERS.read_text(encoding="utf-8"))
    return audit_data, layers_data


def test_pinned_hashes_match_real_files() -> None:
    audit_sha = hashlib.sha256(ast.DEFAULT_AUDIT.read_bytes()).hexdigest()
    layers_sha = hashlib.sha256(ast.DEFAULT_LAYERS.read_bytes()).hexdigest()
    assert audit_sha == ast.PINNED_AUDIT_SHA256
    assert layers_sha == ast.PINNED_LAYERS_SHA256


def test_verify_entries_and_projection_accept_good_rows() -> None:
    audit_data, layers_data = _load_real_audit_and_layers()
    ast._verify_checks(audit_data["checks"])
    for mode, entries in audit_data["by_mode"].items():
        ast._verify_entries(mode, copy.deepcopy(entries), entries)
        proj = layers_data["policies"][mode]
        ast._verify_projection(mode, copy.deepcopy(proj), proj)


def test_verify_entries_rejects_span_and_metadata_mutations() -> None:
    audit_data, _ = _load_real_audit_and_layers()
    mode = next(iter(audit_data["by_mode"]))
    ref_entries = audit_data["by_mode"][mode]

    # top >= skip violation
    bad = copy.deepcopy(ref_entries)
    row = bad[0]["per_span"][0]
    row["top_covered"] = row["skip_covered"] - 1
    with pytest.raises(ValueError, match="span coverage ordering"):
        ast._verify_entries(mode, bad, ref_entries)

    # slots=1 skip == uncut violation
    bad = copy.deepcopy(ref_entries)
    slot1 = next(e for e in bad if e["slots"] == 1)
    row = slot1["per_span"][0]
    delta = row["uncut_covered"] + 1 - row["skip_covered"]
    row["top_covered"] += delta
    row["skip_covered"] += delta
    with pytest.raises(ValueError, match="slots=1 uncut != skip"):
        ast._verify_entries(mode, bad, ref_entries)

    # additive uncut >= feedback_covered violation
    bad = copy.deepcopy(ref_entries)
    additive = next(e for e in bad if e["ranker"] == "additive")
    additive["per_span"][0]["feedback_covered"] = (
        additive["per_span"][0]["uncut_covered"] + 1
    )
    with pytest.raises(ValueError, match="additive uncut < feedback_covered"):
        ast._verify_entries(mode, bad, ref_entries)

    # wrong rate_pct
    bad = copy.deepcopy(ref_entries)
    bad[0]["rate_pct"] = "wrong"
    with pytest.raises(ValueError, match="audit metadata mismatch"):
        ast._verify_entries(mode, bad, ref_entries)

    # wrong cutoff
    bad = copy.deepcopy(ref_entries)
    bad[0]["cutoff"] = "-1.0"
    with pytest.raises(ValueError, match="audit metadata mismatch"):
        ast._verify_entries(mode, bad, ref_entries)

    # wrong feedback_target selection
    bad = copy.deepcopy(ref_entries)
    additive = next(e for e in bad if e["ranker"] == "additive")
    additive["feedback"]["selected_target"] = "__mutated__"
    with pytest.raises(ValueError, match="additive feedback mismatch"):
        ast._verify_entries(mode, bad, ref_entries)


def test_verify_projection_rejects_mutations() -> None:
    _, layers_data = _load_real_audit_and_layers()
    mode = next(iter(layers_data["policies"]))
    ref_proj = layers_data["policies"][mode]

    # mismatched training/projection field
    bad = copy.deepcopy(ref_proj)
    bad["fit_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="projection fit_sha256 mismatch"):
        ast._verify_projection(mode, bad, ref_proj)

    # reordered active_layers
    bad = copy.deepcopy(ref_proj)
    layers_list = list(bad["records"][0]["active_layers"])
    if len(layers_list) >= 2:
        bad["records"][0]["active_layers"] = list(reversed(layers_list))
        with pytest.raises(ValueError, match="projection active_layers mismatch"):
            ast._verify_projection(mode, bad, ref_proj)

    # missing rule
    bad = copy.deepcopy(ref_proj)
    bad["records"] = bad["records"][:-1]
    with pytest.raises(ValueError, match="projection active_layers mismatch"):
        ast._verify_projection(mode, bad, ref_proj)
