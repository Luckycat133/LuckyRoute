import random

import pytest

from scripts import audit_task_rates as scores


def test_symmetric_decomposition_sums_to_direct_rate_difference():
    rng = random.Random(667)

    def draw():
        f = rng.uniform(0, 10)
        return rng.randrange(24), f+rng.uniform(.01, 100), f, rng.randrange(1, 1280)

    for _ in range(200):
        a, b = draw(), draw()
        parts = scores.decompose(a, b)
        reverse = scores.decompose(b, a)
        assert set(parts) == {"answers", "first_text", "length", "remaining", "total"}
        assert all(y == -reverse[k] for k, y in parts.items())
        total = parts.pop("total")
        assert total == pytest.approx(60*(b[0]/b[1]-a[0]/a[1]))
        assert sum(parts.values()) == pytest.approx(total)


@pytest.mark.parametrize("axis,row", [
    ("answers", (2, 10, 2, 8)), ("first_text", (1, 12, 4, 8)),
    ("length", (1, 18, 2, 16)), ("remaining", (1, 13, 2, 8)),
])
def test_only_one_quantity_changes(axis, row):
    result = scores.decompose((1, 10, 2, 8), row)
    total = result.pop("total")
    assert total == result.pop(axis) != 0
    assert not any(result.values())


def test_zero_scores_and_unusable_logs():
    assert not any(scores.decompose((0, 6, 2, 4), (0, 10, 1, 20)).values())
    for invalid in ((1, 0, 0, 1), (-1, 8, 1, 2), (3, 1, 5, 4), (2, 1, 0, 0)):
        with pytest.raises(ValueError):
            scores.decompose((1, 5, 1, 5), invalid)


def test_deleting_each_group_recomputes_the_ratio_and_checks_pairing():
    runs = []
    for i in range(12):
        for arm in scores.gsm.ARMS:
            row = dict(score=dict(correct=arm == scores.gsm.REUSE and i == 5),
                       total_s=2., ttft_ms=100., completion_tokens=8)
            runs.append(dict(block=i, mode=arm, prompts={str(i): row}))
    data = dict(runs=runs)
    report = {"paired_comparisons": {f"{c}_vs_{b}": dict(correct_per_minute_diff=expected)
              for c, b, expected in (
                  (scores.gsm.BASE, scores.gsm.ORIGINAL, 0),
                  (scores.gsm.REUSE, scores.gsm.ORIGINAL, 2.5),
                  (scores.gsm.REUSE, scores.gsm.BASE, 2.5))}}
    results = scores.describe(data, report)
    main = results[f"{scores.gsm.REUSE}_vs_{scores.gsm.BASE}"]
    assert main["minimum"] == main["leave_one_group_out"][5] == 0
    assert main["maximum"] == 60/22
    runs[10]["block"] += 1
    with pytest.raises(ValueError):
        scores.describe(data, report)


def test_rate_family_exact_step_down_with_ties_and_truncation():
    def test(r):
        return dict(assignments=216, as_or_more_extreme=r, p_two_sided=r/216)

    raw = dict(arithmetic=test(6), programming=test(8), prior=test(8))
    adj = scores.adjust(raw)
    assert {p["holm"] for p in adj.values()} == {18/216}
    assert adj["programming"]["raw"] == 8/216
    raw["arithmetic"] = test(200)
    raw["programming"] = test(162)
    assert scores.adjust(raw)["arithmetic"]["holm"] == 1.
    with pytest.raises(ValueError):
        scores.adjust(dict(raw, prior=test(3)))
    with pytest.raises(ValueError):
        scores.adjust(dict(raw, another=test(2)))


def test_swap_endpoint_check_omits_triplets_and_preserves_rate_units():
    from scripts.bench_vnext_e2e import parse_macos_swap_usage as parse

    low = parse("total = 4096.00M used = 512.00M free = 3584.00M")
    high = parse("total = 4096.00M used = 1536.00M free = 2560.00M")
    names = scores.gsm.ARMS
    runs = []
    for i in range(12):
        for arm in names:
            hit = i == 2 and arm == names[0]  # neither policy in the primary contrast
            row = dict(score=dict(correct=arm == names[2] and i == 2),
                       total_s=2., ttft_ms=100., completion_tokens=8)
            runs.append(dict(mode=arm, block=i, prompts={str(i): row}, swap_before=low,
                             swap_after=high if hit else low, swap_delta_mb=1024. if hit else 0.))
    d = dict(runs=runs)
    assert scores.endpoint_check(d, names)["filtered_rate_change"] == 0
    assert scores.endpoint_check(d, names)["omit_one_based"] == [3]
    assert scores.endpoint_check(d, names, 1025)["filtered_rate_change"] == 2.5
    assert scores.endpoint_check(d, names, 0)["filtered_rate_change"] is None
    runs[0]["swap_delta_mb"] = -10
    with pytest.raises(ValueError, match="delta"):
        scores.endpoint_check(d, names)

