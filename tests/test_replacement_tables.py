"""Tests for scripts/verify_replacement_tables.py."""
from __future__ import annotations

import json

import pytest

from scripts import verify_replacement_tables as VRT

RESULTS_DIR = VRT.ROOT / "benchmarks/results"


def _format_md_row(cells):
    return "| " + " | ".join(VRT.values(cells)) + " |"


def _make_md_doc(specs, *, trailing_note="\nTrailing note after table.\n"):
    parts = ["Intro paragraph.\n"]
    for header, rows in specs.items():
        width = len(rows[0])
        names = header.split(" | ")
        parts.append(_format_md_row(names + ["Count"] * (width - len(names))))
        parts.append("|" + "|".join(["---"] * width) + "|")
        for row in rows:
            parts.append(_format_md_row(row))
        parts.append("")
    parts.append(trailing_note.lstrip("\n"))
    return "\n".join(parts)


def _make_tex_doc(label, rows, *, with_addlinespace=True):
    lines = [
        "% Preamble note",
        r"\begin{table}",
        r"\label{tab:" + label + "}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Col A & Col B\\",
        r"\midrule",
    ]
    for idx, row in enumerate(rows):
        lines.append(" & ".join(VRT.values(row)) + r"\\")
        if with_addlinespace and idx == 0 and len(rows) > 1:
            lines.append(r"\addlinespace")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"% Footer spacing note",
        r"\end{table}",
    ])
    return "\n".join(lines)



def test_refresh_markdown_valid_and_idempotent():
    specs = {"Metric | Value": [["alpha", 1000], ["beta", 2]]}
    source = _make_md_doc(specs, trailing_note="Note A\n\nNote B")
    refreshed = VRT.refresh(source, specs, tex=False)
    assert refreshed == source
    assert VRT.refresh(refreshed, specs, tex=False) == refreshed
    assert "Note A\n\nNote B" in refreshed


def test_refresh_tex_valid_idempotent_and_preserves_spacing():
    rows = [["call", 12], ["epoch", 34]]
    source = _make_tex_doc("results", rows, with_addlinespace=True)
    refreshed = VRT.refresh(source, {"results": rows}, tex=True)
    assert refreshed == source
    assert VRT.refresh(refreshed, {"results": rows}, tex=True) == refreshed
    assert r"\addlinespace" in refreshed
    assert "% Footer spacing note" in refreshed


def test_refresh_rejects_duplicate_and_missing_headers():
    rows = [["x", 1]]
    dup_source = _make_md_doc({"Dup | H": rows}) + "\n" + _format_md_row(["Dup | H", "v1"])
    with pytest.raises(ValueError, match="expected one table"):
        VRT.refresh(dup_source, {"Dup | H": rows}, tex=False)

    with pytest.raises(ValueError, match="expected one table"):
        VRT.refresh("No matching table here.\n", {"Missing | H": rows}, tex=False)

    tex_dup = _make_tex_doc("dup", rows) + "\n" + r"\label{tab:dup}"
    with pytest.raises(ValueError, match="expected one table"):
        VRT.refresh(tex_dup, {"dup": rows}, tex=True)


def test_refresh_rejects_invalid_header_width_and_row_count():
    good_rows = [["a", 1], ["b", 2]]
    source = _make_md_doc({"T | H": good_rows})

    with pytest.raises(ValueError, match="column count"):
        VRT.refresh(source.replace("| a | 1 |", "| a | 1 | 9 |"), {"T | H": good_rows})

    bad_row_count = [["a", 1]]
    with pytest.raises(ValueError, match="row count"):
        VRT.refresh(source, {"T | H": bad_row_count}, tex=False)

    lines = source.splitlines()
    lines[3] = "| bad separator |"
    with pytest.raises(ValueError, match="invalid header"):
        VRT.refresh("\n".join(lines), {"T | H": good_rows}, tex=False)


def test_checked_in_row_tracks_changes_in_the_input_report():
    source = json.loads((RESULTS_DIR / "epochs_summary.json").read_text())
    effects = json.loads((RESULTS_DIR / "partition_effects.json").read_text())
    baseline = VRT.tables(RESULTS_DIR)["LUCKYROUTE_METHODOLOGY_VNEXT.md"]
    key = "Server | Calls"
    doc = _make_md_doc({key: baseline[key]})
    source["modes"]["call"]["totals"]["calls"] += 1
    rows = VRT.epochs(source, effects)[key]
    actual = VRT.refresh(doc, {key: rows})
    assert rows[0][1] == baseline[key][0][1]+1
    assert actual != doc
    assert VRT.refresh(actual, {key: baseline[key]}) == doc


def test_rent_table_rejects_malformed_signs_and_request_mismatch():
    rent = json.loads((RESULTS_DIR / "rent_summary.json").read_text(encoding="utf-8"))
    victim = json.loads((RESULTS_DIR / "victim_order_summary.json").read_text(encoding="utf-8"))
    rows = VRT.rent_table(rent, victim)
    assert [r[0] for r in rows] == ["Fixed", "Discount", "Occupancy", "Lifetime", "Wide"]
    assert rows[0][2:6] == [0, 0, 0, 21]

    bad_sign = json.loads((RESULTS_DIR / "rent_summary.json").read_text(encoding="utf-8"))
    bad_sign["totals"]["full"]["saved"] += 1
    with pytest.raises(ValueError, match="inconsistent displacement totals"):
        VRT.rent_table(bad_sign, victim)

    bad_req = json.loads((RESULTS_DIR / "rent_summary.json").read_text(encoding="utf-8"))
    first_req = next(iter(bad_req["per_request"]))
    bad_req["per_request"][first_req]["calls"] += 1
    with pytest.raises(ValueError, match="mismatched per-request metadata"):
        VRT.rent_table(bad_req, victim)


def _load_staging_economics_inputs():
    audit = json.loads((RESULTS_DIR / "staging_audit.json").read_text(encoding="utf-8"))
    layers = json.loads((RESULTS_DIR / "staging_layers.json").read_text(encoding="utf-8"))
    return audit, layers


def test_staging_economics_tables_match_expected_rows():
    audit, layers = _load_staging_economics_inputs()
    tables = VRT.staging_economics(audit, layers)
    slot_rows = tables["Budget audit | Slots"]
    layer_rows = tables["Projection policy | Layers"]
    assert len(slot_rows) == 4
    assert slot_rows[1] == ["Original", 3, 24, 23683, 3915, 23864, 3939, 24027, 33975, 34008]
    assert layer_rows[1] == [
        "Mixture ceiling",
        31,
        23808,
        18025,
        17238,
        17552,
        3058,
        12003,
        17185,
        14772,
    ]


def test_staging_economics_rejects_nonzero_audit_checks():
    audit, layers = _load_staging_economics_inputs()
    bad = json.loads(json.dumps(audit))
    for key, val in bad["checks"].items():
        if isinstance(val, (int, float)):
            bad["checks"][key] = val + 1
            break
    with pytest.raises(ValueError):
        VRT.staging_economics(bad, layers)


def test_staging_economics_rejects_slot3_cutoff_drift():
    audit, layers = _load_staging_economics_inputs()
    bad = json.loads(json.dumps(audit))
    x = next(e for e in bad["by_mode"]["exact"] if e["ranker"] == "additive" and e["slots"] == 3)
    x["cutoff"] = float(x["cutoff"]) + 0.05
    with pytest.raises(ValueError):
        VRT.staging_economics(bad, layers)


def test_staging_economics_rejects_fit_sha256_mismatch_for_ranker_additive_b3():
    audit, layers = _load_staging_economics_inputs()
    bad = json.loads(json.dumps(audit))
    x = next(e for e in bad["by_mode"]["exact"] if e["ranker"] == "additive" and e["slots"] == 3)
    x["fit_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        VRT.staging_economics(bad, layers)


def test_staging_economics_rejects_wrong_totals():
    audit, layers = _load_staging_economics_inputs()
    bad = json.loads(json.dumps(audit))
    x = next(e for e in bad["by_mode"]["exact"] if e["ranker"] == "additive" and e["slots"] == 3)
    x["totals"]["static_covered"] = int(x["totals"]["static_covered"]) + 1
    with pytest.raises(ValueError):
        VRT.staging_economics(bad, layers)


def test_staging_economics_rejects_projection_count_mismatch():
    audit, layers = _load_staging_economics_inputs()
    bad_layers = json.loads(json.dumps(layers))
    y = next(r for r in bad_layers["policies"]["exact"]["records"] if r["rule"] == "certified_95")
    y["totals"]["projections"] = int(y["totals"]["projections"]) + 1
    with pytest.raises(ValueError):
        VRT.staging_economics(audit, bad_layers)


def test_staging_economics_rejects_sparse_floor_exceeding_hits():
    audit, layers = _load_staging_economics_inputs()
    bad_layers = json.loads(json.dumps(layers))
    y = next(r for r in bad_layers["policies"]["exact"]["records"] if r["rule"] == "certified_95")
    y["per_span"][0]["retained_floor"] = int(y["per_span"][0]["hits"]) + 1
    y["totals"]["retained_floor"] = sum(s["retained_floor"] for s in y["per_span"])
    with pytest.raises(ValueError):
        VRT.staging_economics(audit, bad_layers)


def test_staging_economics_rejects_missing_control():
    audit, layers = _load_staging_economics_inputs()
    bad_layers = json.loads(json.dumps(layers))
    recs = bad_layers["policies"]["exact"]["records"]
    bad_layers["policies"]["exact"]["records"] = [r for r in recs if r["rule"] != "last_k32"]
    with pytest.raises(ValueError):
        VRT.staging_economics(audit, bad_layers)


def _stage_report(part):
    return json.loads((RESULTS_DIR / f"staging_{part}.json").read_text())


def test_staging_report_shapes():
    transfer = VRT.staging_transfer(_stage_report("summary"), _stage_report("transfer"))
    assert isinstance(transfer, dict)
    assert len(transfer) == 2
    assert all(isinstance(v, list) and len(v) == 4 for v in transfer.values())

    utility = VRT.staging_utility_scores(_stage_report("utility"), _stage_report("cross"))
    assert isinstance(utility, dict)
    assert any(isinstance(v, list) and len(v) == 12 for v in utility.values())

    guard = VRT.staging_guard_runs(_stage_report("guard"))
    assert isinstance(guard, dict)
    assert any(isinstance(v, list) and len(v) == 8 for v in guard.values())


def test_summary_transfer_mutations_raise():
    summary = _stage_report("summary")
    rows = summary["contrasts"]["math:exact"]["primary_slots3"]
    first_primary = next(r for r in rows if r.get("primary") is True)
    first_primary["sum_delta_covered"] += 1
    with pytest.raises(ValueError):
        VRT.staging_transfer(summary, _stage_report("transfer"))

    transfer_hits = _stage_report("transfer")
    recs = transfer_hits["sparse_by_task"]["math:exact"]["records"]
    cert_row = next(r for r in recs if r.get("rule") == "certified_95")
    cert_row["totals"]["full_hits"] += 1
    with pytest.raises(ValueError):
        VRT.staging_transfer(_stage_report("summary"), transfer_hits)

    transfer_proj = _stage_report("transfer")
    proj_recs = transfer_proj["sparse_by_task"]["math:exact"]["records"]
    proj_row = next(r for r in proj_recs if r.get("rule") == "certified_95")
    proj_row["totals"]["projections"] += 1
    with pytest.raises(ValueError):
        VRT.staging_transfer(_stage_report("summary"), transfer_proj)


@pytest.mark.parametrize("field", ["test_actual", "global_actual", "global_or_off", "test_bound"])
def test_utility_mutations_raise(field):
    utility = _stage_report("utility")
    rec = utility["policies"]["exact"]["records"][0]
    if field == "test_bound":
        rec["test_bound"] = rec["test_actual"] + 1
    else:
        rec[field] += 1
    with pytest.raises(ValueError):
        VRT.staging_utility_scores(utility, _stage_report("cross"))


def test_guard_mutations_raise():
    guard_span = _stage_report("guard")
    guard_span["policies"]["wiki:exact"][0]["runs"][1]["per_span"][0]["min_j100"] = -400
    with pytest.raises(ValueError):
        VRT.staging_guard_runs(guard_span)

    guard_limit = _stage_report("guard")
    del guard_limit["policies"]["wiki:exact"][0]["runs"][0]["limit"]
    with pytest.raises(ValueError):
        VRT.staging_guard_runs(guard_limit)

    guard_stopped = _stage_report("guard")
    runs = guard_stopped["policies"]["wiki:exact"][0]["runs"]
    runs[0]["stopped"] += 1
    with pytest.raises(ValueError):
        VRT.staging_guard_runs(guard_stopped)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0].pop("limit"),
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0].update({"stopped": True}),
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0].update({"stopped": -1}),
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0].update({"stopped": "1"}), # non-int
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0]["per_span"][0].update({"min_j100": -1001}),
        lambda r: r["policies"]["wiki:exact"][0]["runs"][0]["per_span"][0].update({"negative_spans": 999}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0].pop("layer_limit"),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"].reverse(),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0].update({"retired": True}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0].update({"retired": -1}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0].update({"retired": r["policies"]["wiki:exact"][0]["layer_limits"][0]["retired"] + 1}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0]["per_span"][0].update({"min_layer_j100": -201}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0]["per_span"][0].update({"min_j100": -1001}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0]["per_span"][0].update({"negative_spans": 999}),
        lambda r: r["policies"]["wiki:exact"][0]["layer_limits"][0].update({"projections": 0.125}),
    ],
)
def test_staging_guard_runs_invalid_cases(mutate):
    report = _stage_report("guard")
    assert report["policies"]["wiki:exact"][0]["layer_limits"][0]["limit"] == 10
    assert report["policies"]["wiki:exact"][0]["layer_limits"][0]["layer_limit"] == 2
    mutate(report)
    with pytest.raises(ValueError):
        VRT.staging_guard_runs(report)


def test_projection_admission_summary():
    report = json.loads((RESULTS_DIR / "staging_admission.json").read_text())
    rows = VRT.staging_admission_runs(report)["Projection gate | Prior blocks | Higher / tied / lower"]
    assert len(rows) == 14
    transfer_8 = [r for r in rows if r[0] == "Transfer" and r[1] == "8"][0]
    assert transfer_8[2] == "37/4/7" and transfer_8[4] == 1 and transfer_8[5] == 25

@pytest.mark.parametrize("mutate,msg", [
    ("missing_window", "by_window"),
    ("dup_price", "duplicate price"),
    ("j100", "j100 mismatch"),
    ("neg_proj", "invalid integer"),
    ("bool_as_int", "invalid integer"),
    ("changed_demand", "demand or projections"),
    ("invented_policy", "unexpected policy keys"),
    ("neg_count_oob", "span invariant"),
    ("proj_gt_base", "demand or projections"),
])
def test_projection_admission_rejects_mutation(mutate, msg):
    report = json.loads((RESULTS_DIR / "staging_admission.json").read_text())
    rec = report["policies"]["math:exact"][0]
    win8 = rec["by_window"]["8"]
    if mutate == "missing_window":
        del rec["by_window"]["8"]
    elif mutate == "dup_price":
        report["policies"]["math:exact"][1].update(benefit=rec["benefit"], cost=rec["cost"])
    elif mutate == "j100":
        win8["j100"] += 1
    elif mutate == "neg_proj":
        win8["projections"] = -1
    elif mutate == "bool_as_int":
        win8["hits"] = True
    elif mutate == "changed_demand":
        win8["demand"] += 1
    elif mutate == "invented_policy":
        report["policies"]["math:invented"] = report["policies"].pop("math:exact")
    elif mutate == "neg_count_oob":
        win8["negative"] = 13
    elif mutate == "proj_gt_base":
        win8["projections"] = rec["baseline"]["projections"] + 1
    with pytest.raises(ValueError, match=msg):
        VRT.staging_admission_runs(report)


def test_admission_control_summary():
    report = json.loads((RESULTS_DIR / "staging_admission.json").read_text())
    rows = VRT.staging_admission_runs(report)["Admission control | Step | Higher / tied / lower"]
    assert len(rows) == 8
    assert rows[-2:] == [
        ["Transfer", "Skip", "40/8/0", 1, "-44.90", "-42.60"],
        ["Transfer", "Limit", "4/44/0", 1, "-10.00", "-9.80"],
    ]


@pytest.mark.parametrize("mutate,msg", [
    ("missing_mask_hits", "mask_hits"),
    ("mask_waste_bool", "invalid integer"),
    ("mask_waste_gt_demand", "demand"),
    ("limited_pending_low", "-1000"),
    ("open_resolved_pos", "resolved"),
    ("limited_j100_inc", "j100 mismatch"),
    ("limited_demand_inc", "demand"),
    ("limited_proj_zero_cost", "projections"),
])
def test_admission_control_rejects_mutation(mutate, msg):
    report = json.loads((RESULTS_DIR / "staging_admission.json").read_text())
    rec = report["policies"]["math:exact"][0]
    ctrl = rec["controls"]
    lim = ctrl["limited"]
    if mutate == "missing_mask_hits":
        del ctrl["mask_hits"]
    elif mutate == "mask_waste_bool":
        ctrl["mask_waste"] = True
    elif mutate == "mask_waste_gt_demand":
        ctrl["mask_waste"] = rec["baseline"]["demand"] + 1
    elif mutate == "limited_pending_low":
        ctrl["limited_pending100"] = -1001
    elif mutate == "open_resolved_pos":
        ctrl["open_resolved100"] = 1
    elif mutate == "limited_j100_inc":
        lim["j100"] += 1
    elif mutate == "limited_demand_inc":
        lim["demand"] += 1
    elif mutate == "limited_proj_zero_cost":
        rec["cost"] = 0
        lim["projections"] = rec["baseline"]["projections"] + 1
    with pytest.raises(ValueError, match=msg):
        VRT.staging_admission_runs(report)
