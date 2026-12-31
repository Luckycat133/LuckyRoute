# Cross-device policy transfer for offloaded MoE inference

This follow-up asks whether a policy from one host reduces the number of local trials needed to improve decode throughput under a quality budget. The [CPU reference controller](../luckyroute/policy_controller.py) implements bounded transfer, local placement, a paired replay gate, step-boundary changes and rollback. Its profile exporter targets isolated DeepSeek-V4.1 trials. Automated installation, hardware discovery and multi-host evaluation remain future work. This study is separate from the standalone LuckyRoute paper.

## Reproduce the checks

Run from the repository root with Python and NumPy. Neither command loads a checkpoint or starts a model server.

```bash
python3 scripts/replay_policy_controller.py
python3 -m unittest discover -s tests -p test_policy_controller.py
```

The [example](../scripts/replay_policy_controller.py) separates two kinds of evidence.

* **Configuration inspection.** The shipped NemoChonk-Nano-95B profiles contain 10,332 resident slots at 72% residency and 6,888 at 48%. Using the 72% profile as the source and the 48% penalty vector as a ceiling leaves 4 of 28 layers with nonzero penalties, down from 14. A zero late in the source vector limits every earlier layer under the monotonicity constraint. This check uses two configurations, with no claim about device performance or quality.
* **Synthetic CPU replay.** An independent, two-layer fixture uses a binary vocabulary and scripted rates. The controller rejects one trial for both quality metrics, stages a second trial, then returns to the exact policy after two bad windows. Synthetic values exercise the state machine only.

## What can transfer

Each controller binds a trusted zero-penalty policy and local limits to one host, model and workload. The model key should identify the exact checkpoint, tokenizer, router score space and serving build. The workload key should distinguish at least the context range, request mix and speculative decoding mode. Start a new controller when any of these changes.

The source supplies per-layer penalties and rank-zero scales, an anchor scale, draft length and prefetch cap. The model, workload and layer count must match. The target retains its own per-layer capacities $c_i$. With local slot cost $s_i$ in bytes, startup requires

$$
\sum_i c_i s_i \le B_{\mathrm{expert}}, \qquad 1 \le c_i \le E.
$$

The caller reserves memory for dense weights, KV state, staging buffers, the operating system and other users before setting the expert budget. The controller never resizes an active slot table. Changing capacities requires a fresh layout and fresh evidence.

For source penalties $d_i$ and local upper bounds $u_i$, the proposed taper is

$$
\hat d_i = \min_{j\ge i} \min(d_j,u_j).
$$

One backward scan computes the largest feasible nondecreasing vector in linear time. Any feasible vector $x$ satisfies $x_i\le x_j\le\min(d_j,u_j)$ for every $j\ge i$. The suffix minima attain these bounds simultaneously. With nonnegative penalties, smaller rank-zero and anchor scales protect those choices more strongly. The controller caps both scales, limits prefetch and enforces at most 15 draft tokens plus one anchor. These are bounds on numerical controls. Only replay can assess the resulting distribution shift.

### Projecting a mixture limit

A source may instead nominate a maximum total variation (TV) between the original and proposed normalized gate weights. This path requires zero additive penalties, unit rank and anchor scales, and a local `Limits.tv_ceiling` strictly below one. Leaving the local ceiling unset disables the path. The proposed threshold is the smaller of the source and local limits. Crediting earlier loads before admission also needs `allow_credit_paid=True`. A TV limit of zero still requests a routing intervention, so it cannot stand in for the exact fallback.

Calling `trial.mass_profile()` returns a fresh profile dictionary. It emits the target capacities and, when supplied, the target roster. It disables redundancy and rank penalties and requires causal block routing. The runner must separately select the matching checkpoint, score function, draft length and prefetch cap. The conversion performs no I/O. Tests compare the exported profiles against the four corresponding dynamic and fixed-mask benchmark configurations.

### Deciding whether to reuse a source roster

The transfer unit is a table of block touch counts. A layer records one touch for an expert even if several positions in the same block selected it. The source and target must share expert identities and layer order. A layer split, different quantization build or expert permutation requires a new check. The target never reuses source slot numbers. A logical roster affects eligibility only. The serving engine must still resolve every selected expert against the physical slot table.

For local probe counts $x_{\ell e}$, let $H(R)$ be their sum over a proposed roster $R$. Let $L$ be the local top-count roster, $S$ the source ranking cut at the **local** capacities, and $H_0=\sum_\ell(c_\ell/E)\sum_e x_{\ell e}$ the expected coverage of a uniform random roster. Test

$$
2\big(H(S)-H_0\big)>H(L)-H_0.
$$

This heuristic demands more than half the best empirical excess coverage. If it fails, use $L$. On success, hold out each 64-position local chunk in turn. Within each layer normalize source and remaining local counts separately and blend them with source weights $0,1/4,1/2,3/4,15/16,1$. Select the weight minimizing total cold requests over the omitted chunks. Break ties toward the smaller weight, then refit on the complete probe. A short probe is noisy, and a pass gives no guarantee on a later workload.

`controller.nominate_screened(prior, source, chunks, source_blocks=..., local_blocks=...)` returns the pending trial and fit diagnostics. The count limits are the actual numbers of distinct blocks, including any variable widths. The call requires at least two complete local chunks. Only the caller can establish that no scored target leaked into those chunks. The [transfer study](LUCKYROUTE_METHODOLOGY_VNEXT.md) uses the same evaluation suffix at every probe length. Its audit round-trips each proposal through the controller and the serving slot parser before comparing mask fingerprints. No proposal is staged on the strength of fixed-route counts.

### What the transfer tests establish

The [fixed-route stress test](../benchmarks/results/transfer_stress.json) uses 33 combinations of source quality and local sample size on a common confirmation suffix. Raw pooling increases requests in 23 cases. Screening alone leaves eight regressions. Selecting the weight after screening improves nine cases, ties the other 24 and misses some gains from clean sources. These cases share data and are not independent trials.

The [teacher-forced comparison](../benchmarks/results/transfer_quality_summary.json) reruns DeepSeek-V4.1 on the same host using 12 new passages. The uncorrupted source is a separate sample of WikiText-2. With 128 probe positions, the selected blend changes simulated requests from 76,540 to 32,934 at the same mixture ceiling. Its perplexity change is −1.47% with a paired 95% interval of [−2.90, +0.17]%. The selected blend at 512 probe positions uses 18.50% more requests than the clean source alone. The [history replay](../benchmarks/results/history_summary.json) also shows how a changing eligibility mask can reduce apparent misses while increasing mandatory transfers. Measure actual demand before deploying a candidate. No timing comparison across hosts has been established.

## Local replay contract

1. Construct `PolicyController(exact, limits)` from trusted target data. Pin the scored labels in their original order with `hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()`. Set the vocabulary size, a per-layer penalty ceiling, the KL budget in nats per token and the allowed fractional PPL increase.
2. Call `trial = controller.nominate(prior)`. Evaluate **the projected candidate** in `trial.candidate`. A newer nomination supersedes the previous unscored trial. Foreign, consumed or expired trials cannot stage a change. A trial may finish staging while its age in steps is strictly below `max_age_steps`. Its installation at the next boundary may therefore occur at age `max_age_steps`.
3. On the target host, teacher-force the exact and candidate policies on identical held-out prefixes. Stream chunks of `(exact_logits, candidate_logits, labels)` with shapes `[tokens, vocabulary]`, `[tokens, vocabulary]` and `[tokens]`. Use the same label positions for both policies. At least 2,048 scored tokens are required. The controller verifies the vocabulary width, labels, digest and finiteness. Its working memory scales with one chunk.
4. Measure decode throughput and draft acceptance separately for the **incumbent and candidate** on paired local requests. Keep prompt order, cache state, decoding parameters and available memory comparable. Report completed tokens per decode second and accepted draft tokens divided by proposed draft tokens. Teacher-forced evaluation time does not measure decode throughput.
5. Call `controller.stage(trial, measured_on=host, chunks=chunks, incumbent=before, candidate=after)`, passing validated `Rates` objects. The result includes token count, both quality metrics and failed checks. An empty failure list queues the policy. Every layer of a step continues to use its captured snapshot.

Let $p_t$ be the exact distribution and $q_t$ the candidate distribution at the same prefix. The controller uses the direction in [the repository evaluator](../benchmarks/multimodel_ppl_bench.py). Reversing the arguments changes the score and invalidates the threshold.

$$
K = \frac{1}{N}\sum_t\sum_v p_t(v)\log\frac{p_t(v)}{q_t(v)},\qquad
D = \exp\left(\frac{1}{N}\sum_t\log\frac{p_t(y_t)}{q_t(y_t)}\right)-1.
$$

The gate requires $K\le\tau_K$ and $D\le\tau_D$. For example, a PPL budget of 0.02 permits a 2% increase. The default minimum throughput gain is 1% over the paired incumbent. Candidate acceptance must retain at least 95% of the larger of the paired incumbent rate and the stored acceptance reference. An incumbent already below its throughput floor blocks promotion.

The caller is trusted to produce aligned contexts, faithful logits and local timings. The digest detects changes in scored labels and order. It cannot verify token prefixes, hardware provenance, execution settings or independence from training data. Historical aggregate KL or throughput reports alone cannot promote a candidate. Fixed thresholds are operational checks with no statistical coverage guarantee.

## State transitions

A single scheduler calls `snapshot = controller.begin_step(step)` with consecutive step numbers starting at one. It shares that immutable snapshot across all layers. Scoring runs outside the lock. A second identity and age check under the lock prevents a slow replay from staging an obsolete proposal. The default lifetime is 256 decode steps through installation.

| Event | Controller action |
|---|---|
| Passing replay | Stage one change for the next boundary and keep the incumbent as fallback. |
| New revision | Reset the window counter. Require consecutive healthy windows before accepting another nomination. |
| Healthy window | Reset the consecutive failure count. |
| Missing window or a rate below its floor | Cancel uninstalled work and increment the consecutive failure count. |
| Failure count reaches the configured limit | Latch rollback. A later good window cannot cancel it. |
| Next boundary after rollback is latched | Restore the previous policy with a fresh revision. Quarantine the failed projected policy on this controller for the cooldown period. If the restored policy also fails, return to exact routing. |

For each monitored revision, send disjoint windows to `controller.observe(snapshot, window, rates)` starting at one. Send `None` for an unavailable measurement. The scheduler must emit these events, including timeouts. The controller has no background timer. Stale snapshots, duplicate windows and skipped indices are rejected. By default, three consecutive windows below either floor trigger rollback, and the cooldown lasts 512 decode steps. Each floor uses 95% of the highest replay reference retained for that metric on the active chain. A succession of small improvements over slowing local baselines cannot progressively lower these floors.

The controller also checks for complete loss of telemetry at each step boundary. After `max_silent_steps` steps (256 by default) without a valid window event since activation or the last observation, it rolls back immediately, even if a different switch is already queued. An explicitly missing window counts toward the consecutive failure limit. A rejected or out-of-order event cannot reset the silence deadline. The trusted exact policy needs no heartbeat. A serving adapter must additionally check timestamps and enforce a wall-clock timeout if decoding itself stalls.

## Measurements needed before deployment

* **Startup and memory.** Probe sustained bandwidth, random slab latency, layer compute and free wired memory on the target. Treat five seconds and 128 tokens as probe budget targets. Record probe overhead, the reserved KV budget and the realized slot allocation independently.
* **Search value.** Compare a local static policy, local-only search, a mismatched or stale source prior and a matching source prior at equal local trial budgets. Apply the same gate and watchdog to every search arm. Count rejected trials and all calibration time. Report time to the first passing candidate, net tokens per second including search, and rollback frequency. Use a separate final test split after any adaptive selection.
* **Runtime integration.** Implement an adapter that pins one revision for the full forward pass, with a fixed slot table and rollback-safe prefetch state. Measure switch latency, stalls, TTFT, cache pressure and p99 decode latency. Inject delayed replays, missing telemetry and workload shifts. Verify the lower-overhead target of less than 1% against a controller-disabled run.
* **Transfer matrix.** Test both directions between Apple Silicon hosts with different memory sizes, then a discrete GPU with host offload. Randomize paired run order, retain raw per-request outcomes and report uncertainty across independent requests. Keep hardware runs, emulated budgets and CPU replays in separate result sets.

Shared prior storage, signed snapshots, automatic probing, mixed-precision layout changes and backend actuation remain outside this prototype. Any future search procedure may nominate numeric candidates only. It must pass the same local gate before serving.
