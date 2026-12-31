import math
import pytest

from benchmarks import quality_bench as q


def test_try_eval_math_float_fractions_and_roots():
    assert q._try_eval_math_float(r"\frac{1}{2}") == pytest.approx(0.5)
    assert q._try_eval_math_float(r"\sqrt{16}") == pytest.approx(4.0)
    assert q._try_eval_math_float(r"\frac{\sqrt{9}}{2}") == pytest.approx(1.5)
    assert q._try_eval_math_float(r"\sqrt{-1}") is None


def test_try_eval_math_float_precedence_and_literals():
    assert q._try_eval_math_float("2 + 3 * 4") == pytest.approx(14.0)
    assert q._try_eval_math_float("-5") == pytest.approx(-5.0)
    assert q._try_eval_math_float("+3.5") == pytest.approx(3.5)
    assert q._try_eval_math_float("1e-3") == pytest.approx(1e-3)
    assert q._try_eval_math_float("pi") == pytest.approx(math.pi)
    assert q._try_eval_math_float("1,234.5") == pytest.approx(1234.5)


def test_try_eval_math_float_rejects_invalid():
    for expr in (
        "1,2",
        "inf",
        "nan",
        "1e9999",
        "foo",
        "2 + * 3",
        "(1).real",
        "import os",
        "x" * 5000,
    ):
        assert q._try_eval_math_float(expr) is None


def test_mcnemar_exact_p():
    n = 2000
    a = [True] * (n // 2) + [False] * (n // 2)
    b = [False] * (n // 2) + [True] * (n // 2)
    p_val = q.mcnemar_exact_p(a, b)
    assert p_val == pytest.approx(1.0)

    one_sided_large_a = [True] * n
    one_sided_large_b = [False] * n
    assert q.mcnemar_exact_p(one_sided_large_a, one_sided_large_b) == 0.0

    with pytest.raises(ValueError):
        q.mcnemar_exact_p([True, False], [True])

    one_sided_a = [True] * 10
    one_sided_b = [False] * 10
    assert q.mcnemar_exact_p(one_sided_a, one_sided_b) == pytest.approx(2.0 / (2**10), rel=1e-3)

    orig_a = [True, False, True, True]
    orig_b = [True, False, True, True]
    assert q.mcnemar_exact_p(orig_a, orig_b) == pytest.approx(1.0)


def test_run_eval_requires_quiet_gpu(monkeypatch):
    monkeypatch.delenv("LUCKYROUTE_QUIET_GPU", raising=False)

    def _fail_probe(*args, **kwargs):
        pytest.fail("load_hw_probe should not be called before quiet GPU guard")

    monkeypatch.setattr(q, "load_hw_probe", _fail_probe, raising=False)

    with pytest.raises(RuntimeError, match="quiet_gpu_runner"):
        q.run_eval([], [], 0, 0)


def test_extract_last_boxed_latest_command():
    assert q.extract_last_boxed(r"\boxed{1} and \fbox{2}") == "2"
    assert q.extract_last_boxed(r"\fbox{1} and \boxed{2}") == "2"
    assert q.extract_last_boxed(r"\boxed{a} and \boxed{b}") == "b"


def test_extract_last_boxed_missing_or_malformed():
    assert q.extract_last_boxed("no box here") == ""
    assert q.extract_last_boxed(r"\boxed{unclosed") == ""
    assert q.extract_last_boxed(r"\boxed{}") == ""


def test_extract_last_boxed_markers_and_formatting():
    text = "Line 1\nFinal answer is 42\nLine 3\n#### 99"
    assert q.extract_last_boxed(text) == "99"
    text2 = "#### 10\nFinal answer is 77\n"
    assert q.extract_last_boxed(text2) == "77"
    assert q.extract_last_boxed(r"  \boxed{  {a + b}  }  ") == "{a + b}"
    assert q.extract_last_boxed(r"\boxed{\frac{1}{\sqrt{2}}}") == r"\frac{1}{\sqrt{2}}"


def test_grade_math500_cases():
    assert q.grade_math500(r"\boxed{(1+2}", "1+2")[0] is False
    assert q.grade_math500(r"\boxed{\frac{\sqrt{4}}{2}*\pi}", r"\pi")[0] is True
    assert q.grade_math500(r"\boxed{2^3}", "8")[0] is True
    assert q.grade_math500(r"\boxed{1.00005}", "1")[0] is True
    assert q.grade_math500(r"\boxed{1,2}", "12")[0] is False
    assert q.grade_math500(r"\boxed{inf}", "1")[0] is False
    assert q.grade_math500(r"\boxed{nan}", "1")[0] is False
    assert q.grade_math500(r"\boxed{10^1000000}", "1")[0] is False
