"""Unit and simulation tests for LuckyRoute v2 Pillar A (SafeOpt + Shadow-Probe RSI)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from luckyroute.safeopt_rsi import (
    AsyncShadowProbeEstimator,
    AtomicDoubleBufferConfig,
    CandidateConfig,
    RegimeTTLBlacklist,
    SPRTReplayGate,
    SafeOptKLPosterior,
    SafeOptRSIConfig,
    SafeOptRSIController,
    simulate_safeopt_rsi,
)


def _make_ladder(n_layers: int = 8) -> tuple[CandidateConfig, list[CandidateConfig]]:
    caps = tuple([64] * n_layers)
    exact = CandidateConfig(theta_key="exact", deltas=tuple([0.0] * n_layers), caps=caps)
    depth = np.linspace(0.0, 1.0, n_layers)
    taper = np.power(depth, 1.8)
    cands = [exact]
    for idx, sc in enumerate([0.08, 0.16, 0.24, 0.45, 0.70, 0.95], start=1):
        cands.append(
            CandidateConfig(
                theta_key=f"cand_{idx}_s{sc:.2f}",
                deltas=tuple(round(float(sc * t), 5) for t in taper),
                caps=caps,
            )
        )
    return exact, cands


# ---------------------------------------------------------------------------
# Gap (a): Pessimistic SafeOpt Safety Barrier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["linear_poly", "rbf"])
def test_safeopt_safety_barrier_restricts_to_certified_safe_set(kernel: str) -> None:
    exact, cands = _make_ladder(n_layers=8)
    cfg = SafeOptRSIConfig(
        tau_kl=0.015,
        beta_0=2.0,
        kernel=kernel,
        kl_noise_std=0.002,
        rbf_signal_std=0.025,
    )
    post = SafeOptKLPosterior(cfg, base_caps=exact.caps)

    # Exact policy is analytically 0.0-ULP safe with zero uncertainty
    exact_est = post.predict(exact)
    assert exact_est.mu_kl == 0.0
    assert exact_est.sigma_kl == 0.0
    assert exact_est.ucb_kl == 0.0
    assert exact_est.is_safe is True

    # Feed safe low-delta observations and an unsafe high-delta observation
    post.update(cands[0], observed_kl=0.0, observed_tps=24.0)
    post.update(cands[1], observed_kl=0.002, observed_tps=31.0)
    post.update(cands[2], observed_kl=0.006, observed_tps=37.0)
    post.update(cands[-1], observed_kl=0.060, observed_tps=60.0)  # Huge TPS but unsafe KL!

    safe_set = post.certified_safe_set(cands)
    safe_keys = {c.theta_key for c, _ in safe_set}
    assert exact.theta_key in safe_keys
    assert cands[-1].theta_key not in safe_keys

    # Every returned member strictly satisfies mu_kl + beta_t * sigma_kl <= tau_kl
    for _, est in safe_set:
        assert est.ucb_kl == pytest.approx(est.mu_kl + est.beta_t * est.sigma_kl, rel=1e-9)
        assert est.ucb_kl <= cfg.tau_kl + 1e-12

    # Selection never picks the high-TPS unsafe candidate
    chosen = post.select_safe_candidate(cands)
    assert chosen is not None
    chosen_cand, chosen_est = chosen
    assert chosen_est.is_safe is True
    assert chosen_cand.theta_key != cands[-1].theta_key


def test_safeopt_controller_blocks_starting_replay_for_unsafe_candidate() -> None:
    exact, cands = _make_ladder(n_layers=8)
    cfg = SafeOptRSIConfig(tau_kl=0.015, beta_0=2.0, kl_noise_std=0.002)
    ctrl = SafeOptRSIController(exact, cfg)
    ctrl.posterior.update(cands[-1], observed_kl=0.055, observed_tps=58.0)

    with pytest.raises(ValueError, match="SafeOpt safety barrier"):
        ctrl.start_candidate_replay(cands[-1])


# ---------------------------------------------------------------------------
# Gap (b): 1-2% Async Shadow-Probe Horvitz-Thompson Estimator
# ---------------------------------------------------------------------------


def test_shadow_probe_enforces_rate_bounds_and_idle_gating() -> None:
    with pytest.raises(ValueError):
        AsyncShadowProbeEstimator(n_layers=8, p_probe=0.005)
    with pytest.raises(ValueError):
        AsyncShadowProbeEstimator(n_layers=8, p_probe=0.05)

    est = AsyncShadowProbeEstimator(n_layers=8, p_probe=0.015, seed=7)
    called = 0

    def _grad_fn() -> np.ndarray:
        nonlocal called
        called += 1
        return np.ones(8, dtype=np.float64)

    # Busy NVMe windows NEVER trigger shadow probes
    for t in range(500):
        sample = est.maybe_probe(step=t, nvme_idle=False, counterfactual_grad_fn=_grad_fn)
        assert sample.probed is False
        assert np.all(sample.ht_kl_grad == 0.0)
    assert called == 0
    assert est.idle_windows_seen == 0


def test_shadow_probe_horvitz_thompson_is_unbiased() -> None:
    """Monte Carlo verification that E[(I[probed]/p_probe) * K'_L] == K'_L."""
    n_layers = 6
    p_probe = 0.015
    true_grad = np.array([0.12, 0.08, 0.05, 0.025, 0.012, 0.005], dtype=np.float64)
    rng = np.random.default_rng(1234)
    est = AsyncShadowProbeEstimator(n_layers=n_layers, p_probe=p_probe, seed=1234)

    n_windows = 12000
    for step in range(n_windows):
        est.maybe_probe(
            step=step,
            nvme_idle=True,
            counterfactual_grad_fn=lambda: true_grad + rng.normal(0.0, 0.002, size=n_layers),
        )

    # Realized probe rate lies cleanly inside [0.01, 0.02] around 0.015
    assert 0.010 <= est.realized_probe_rate <= 0.020
    mean_ht = est.mean_gradient_estimate()
    se_ht = est.gradient_standard_error()

    # True gradient lies well within 3 standard errors of HT mean for every layer
    z_scores = np.abs(mean_ht - true_grad) / np.maximum(se_ht, 1e-12)
    assert np.all(z_scores < 3.5), f"HT estimator biased: z={z_scores}"


# ---------------------------------------------------------------------------
# Gap (c): SPRT / Min-Token (>= 2,048) Replay Gate
# ---------------------------------------------------------------------------


def test_sprt_gate_rejects_sub_2048_min_tokens_config() -> None:
    with pytest.raises(ValueError, match="2048"):
        SafeOptRSIConfig(sprt_min_tokens=256)
    with pytest.raises(ValueError, match="2048"):
        SafeOptRSIConfig(sprt_min_tokens=2047)


def test_sprt_gate_never_decides_before_2048_tokens_then_decides_accurately() -> None:
    cfg = SafeOptRSIConfig(
        tau_kl=0.015,
        sprt_min_tokens=2048,
        sprt_indifference_margin=0.003,
        sprt_token_kl_std=0.04,
    )
    rng = np.random.default_rng(99)

    # Case 1: Clearly safe candidate (true KL = 0.005 << 0.015)
    gate_safe = SPRTReplayGate(cfg)
    for _ in range(7):  # 7 * 256 = 1792 < 2048 -> MUST stay "continue"
        dec = gate_safe.observe_token_kls(np.maximum(0.0, rng.normal(0.005, 0.015, size=256)))
        assert dec.min_tokens_met is False
        assert dec.status == "continue"
    dec_final = gate_safe.observe_token_kls(np.maximum(0.0, rng.normal(0.005, 0.015, size=256)))
    assert dec_final.n_tokens == 2048
    assert dec_final.min_tokens_met is True
    assert dec_final.status == "promote"

    # Case 2: Clearly unsafe candidate (true KL = 0.035 >> 0.015)
    gate_bad = SPRTReplayGate(cfg)
    dec_early = gate_bad.observe_token_kls(np.full(512, 0.08, dtype=np.float64))
    assert dec_early.status == "continue"  # Even extreme KL waits for min_tokens=2048!
    dec_reject = gate_bad.observe_token_kls(np.full(1536, 0.035, dtype=np.float64))
    assert dec_reject.n_tokens == 2048
    assert dec_reject.status == "reject"


def test_sprt_gate_paired_logit_chunks_exact_zero_kl() -> None:
    cfg = SafeOptRSIConfig(tau_kl=0.015, sprt_min_tokens=2048)
    gate = SPRTReplayGate(cfg)
    rng = np.random.default_rng(17)
    vocab = 32
    for _ in range(4):
        logits = rng.normal(0.0, 1.0, size=(512, vocab))
        labels = rng.integers(0, vocab, size=512)
        dec = gate.observe_logit_chunk(logits, logits.copy(), labels)
    assert dec.n_tokens == 2048
    assert dec.mean_kl == pytest.approx(0.0, abs=1e-12)
    assert dec.ppl_increase == pytest.approx(0.0, abs=1e-12)
    assert dec.status == "promote"


# ---------------------------------------------------------------------------
# Gap (d): Regime-Clustered TTL Blacklist + Atomic Double-Buffer Commit
# ---------------------------------------------------------------------------


def test_regime_ttl_blacklist_isolates_regimes_and_decays_exponentially() -> None:
    bl = RegimeTTLBlacklist(
        base_ttl_steps=100,
        backoff_factor=2.0,
        max_ttl_steps=1000,
        decay_half_life_steps=400,
    )
    ttl1 = bl.record_failure("host-m2u", "math", "taper_05", step=10)
    assert ttl1 == 100
    assert bl.is_blocked("host-m2u", "math", "taper_05", step=50) is True
    # Different regime cluster is NOT banned (no global permanent ban!)
    assert bl.is_blocked("host-m2u", "coding", "taper_05", step=50) is False
    # Different fingerprint is NOT banned
    assert bl.is_blocked("host-m5pro", "math", "taper_05", step=50) is False
    # Expires cleanly at step 10 + 100 = 110
    assert bl.is_blocked("host-m2u", "math", "taper_05", step=110) is False

    # Immediate repeat failure backs off exponentially (TTL > base_ttl_steps)
    ttl2 = bl.record_failure("host-m2u", "math", "taper_05", step=110)
    assert ttl2 > ttl1

    # After long recovery (many half-lives), strikes decay back near 0 so TTL resets near base
    ttl3 = bl.record_failure("host-m2u", "math", "taper_05", step=5000)
    assert ttl3 == 100


def test_atomic_double_buffer_prevents_mid_forward_slot_table_mismatch() -> None:
    exact, cands = _make_ladder(n_layers=6)
    shifted = CandidateConfig(
        theta_key="shifted_caps",
        deltas=cands[2].deltas,
        caps=(80, 72, 64, 60, 56, 52),
    )
    buf = AtomicDoubleBufferConfig(exact, fingerprint="m2u", regime_cluster="coding")

    # Start decode step 1 -> pinned to revision 0, slot_table_version 0
    snap1 = buf.begin_decode_step(1)
    assert snap1.revision == 0
    assert snap1.slot_table_version == 0
    layer0_before = buf.get_layer_config(0)

    # Stage a new config MID-FORWARD (between layer 0 and layer 5)
    buf.stage_config(shifted, regime_cluster="coding")
    assert buf.has_staged_config is True

    # Attempting to commit mid-decode-step MUST fail loudly!
    with pytest.raises(RuntimeError, match="mid-decode-step"):
        buf.commit_staged_config()

    # Remaining layers in step 1 MUST still see the exact same revision & slot table
    for l_idx in range(6):
        delta_l, cap_l, rev, stv = buf.get_layer_config(l_idx)
        assert rev == snap1.revision == 0
        assert stv == snap1.slot_table_version == 0
        assert delta_l == 0.0
        assert cap_l == 64
    assert buf.get_layer_config(0) == layer0_before

    # Close step 1; step 2 boundary atomically swaps back -> front
    buf.end_decode_step(1)
    snap2 = buf.begin_decode_step(2)
    assert snap2.revision == 1
    assert snap2.slot_table_version == 1
    assert snap2.config == shifted
    for l_idx in range(6):
        delta_l, cap_l, rev, stv = buf.get_layer_config(l_idx)
        assert rev == 1
        assert stv == 1
        assert cap_l == shifted.caps[l_idx]
    buf.end_decode_step(2)

    # Explicit boundary commit outside an active decode step succeeds cleanly
    buf.stage_config(exact, regime_cluster="math")
    assert buf.commit_staged_config() is True
    assert buf.active_snapshot.revision == 2
    assert buf.active_snapshot.slot_table_version == 2
    assert buf.active_snapshot.regime_cluster == "math"
    assert buf.commit_staged_config() is False  # Idempotent when nothing staged


# ---------------------------------------------------------------------------
# End-to-End SafeOpt RSI Simulation
# ---------------------------------------------------------------------------


def test_simulate_safeopt_rsi_eliminates_violations_and_variance() -> None:
    res = simulate_safeopt_rsi(
        n_layers=40,
        n_candidates=24,
        n_rounds=36,
        n_idle_windows=4000,
        tau_kl=0.015,
        p_probe=0.015,
        seed=42,
    )
    # SafeOpt achieves 0% safety violations while unconstrained LinUCB violates frequently
    assert res["safeopt_violation_rate"] == 0.0
    assert res["linucb_violation_rate"] > 0.25
    # Achieves strong certified safe throughput efficiency
    assert res["safeopt_tps_efficiency_pct"] > 70.0
    # Shadow-probe rate strictly within 1-2% with low HT L2 error
    assert 0.01 <= res["shadow_probe_realized_rate"] <= 0.02
    assert res["shadow_probe_ht_rel_l2_error"] < 0.35
    # 2,048-token SPRT sharply lowers false-reject rate vs 256-token naive gate
    assert res["gate_sprt_2048tok_false_reject_rate"] < res["gate_256tok_false_reject_rate"]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"kl_noise_std": 0.0},
        {"kl_noise_std": -0.01},
        {"tps_noise_std": 0.0},
        {"kl_prior_lambda": 0.0},
        {"tps_prior_lambda": -1.0},
        {"rbf_lengthscale": 0.0},
        {"rbf_signal_std": -0.05},
        {"sprt_token_kl_std": 0.0},
        {"max_ppl_increase": -0.01},
    ],
)
def test_safeopt_config_rejects_nonpositive_hyperparameters(bad_kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SafeOptRSIConfig(**bad_kwargs)


def test_sprt_mixed_token_kl_and_logit_chunks_do_not_dilute_ppl() -> None:
    """Regression: ppl_increase must divide by _n_logit_tokens, not total _n_tokens."""
    cfg = SafeOptRSIConfig(tau_kl=0.05, sprt_min_tokens=2048, max_ppl_increase=0.02)
    gate_pure = SPRTReplayGate(cfg)
    gate_mixed = SPRTReplayGate(cfg)

    # Construct 256 logit tokens with exact constant NLL delta = 0.05 -> PPL increase = expm1(0.05) ~= 0.05127 > 0.02
    exact_logits = np.zeros((256, 4), dtype=np.float64)
    cand_logits = np.zeros((256, 4), dtype=np.float64)
    cand_logits[:, 0] = -0.06  # Lower candidate log-prob on target token 0 -> positive NLL delta
    labels = np.zeros(256, dtype=np.int64)

    dec_pure = gate_pure.observe_logit_chunk(exact_logits, cand_logits, labels)
    # In mixed gate, first add 2,048 scalar zero-KL tokens, THEN the same 256 logit tokens
    gate_mixed.observe_token_kls(np.zeros(2048, dtype=np.float64))
    dec_mixed = gate_mixed.observe_logit_chunk(exact_logits, cand_logits, labels)

    assert dec_pure.ppl_increase is not None
    assert dec_mixed.ppl_increase == pytest.approx(dec_pure.ppl_increase, rel=1e-12)
    assert dec_mixed.ppl_increase > cfg.max_ppl_increase
    assert dec_mixed.status == "reject"
    assert dec_mixed.reason == "ppl_ceiling_exceeded"


def test_controller_step_shadow_probe_integrates_counterfactual_feedback_into_posterior() -> None:
    """Regression: SafeOptRSIController.step_shadow_probe updates gradient and KL posterior."""
    exact, cands = _make_ladder(n_layers=6)
    cfg = SafeOptRSIConfig(tau_kl=0.015, p_probe=0.02, sprt_min_tokens=2048)
    ctrl = SafeOptRSIController(exact, cfg, seed=11)
    # Activate a non-exact candidate via boundary swap
    ctrl.buffer.stage_config(cands[1], regime_cluster="coding")
    ctrl.begin_decode_step(1)
    obs_before = ctrl.posterior.n_observations

    true_grad = np.array([0.05, 0.04, 0.03, 0.02, 0.01, 0.005], dtype=np.float64)
    probed_count = 0
    for w in range(1, 501):
        sample = ctrl.step_shadow_probe(
            nvme_idle=True,
            counterfactual_grad_fn=lambda: (true_grad, 0.004),
            observed_tps=32.0,
            step=w,
        )
        if sample.probed:
            probed_count += 1
    ctrl.end_decode_step(1)

    assert probed_count > 0
    assert ctrl.shadow_posterior_updates == probed_count
    assert ctrl.posterior.n_observations == obs_before + probed_count
    assert np.all(ctrl.last_counterfactual_grad > 0.0)
