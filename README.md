# LuckyRoute

LuckyRoute studies how to run a mixture-of-experts language model when only part of its expert weights fits in memory. In speculative decoding, several positions can share an expert load. A verifier must also decide which of those requests a position may see. This repository includes an Apple Silicon serving implementation, NumPy reference algorithms, compact replay data and a paper, its supplement and four technical notes.

[Paper](docs/paper/luckyroute_paper.pdf) · [Supplement](docs/paper/luckyroute_supplement.pdf) · [Online control and prefetch](docs/paper/online_controller.pdf) · [Pricing note](docs/paper/online_pricing.pdf) · [Credit capacity](docs/paper/credit_capacity.pdf) · [Cache restoration](docs/paper/strict_restoration.pdf) · [Reproduction guide](docs/paper/CAMERA_READY_CHECKLIST.md) · [Evidence and limitations](docs/paper/REBUTTAL_FAQ.md)

**Routing changes can change the model's answer.** Prefix recovery prevents a later position from influencing an earlier one through the routing rule within the same block, given the same gate inputs and starting cache. A rejected draft may still affect later cache state. The separate [committed-history study](docs/LUCKYROUTE_METHODOLOGY_VNEXT.md) examines that limitation.

## Try the algorithms without a checkpoint

From the repository root, use a Python environment with NumPy. These examples read local artifacts. They do not start a model server.

```bash
python3 scripts/audit_verification_oracle.py
python3 scripts/audit_mixture_oracle.py
python3 scripts/replay_policy_controller.py
```

The first two commands compute offline limits on reuse for fixed routing inputs. The third checks transfer and rollback on a synthetic fixture. To check the published tables, install pytest in the same environment. Tectonic builds the manuscripts.

```bash
python3 -m pytest -q -m "not gpu"
bash scripts/reproduce_paper.sh --cpu-only
python3 scripts/verify_pricing_table.py
tectonic docs/paper/luckyroute_paper.tex
tectonic docs/paper/luckyroute_supplement.tex
tectonic docs/paper/online_pricing.tex
tectonic docs/paper/online_controller.tex
python3 scripts/audit_unified_scenarios.py
tectonic docs/paper/strict_restoration.tex
tectonic docs/paper/credit_capacity.tex
```

The CPU checks recompute statistics from the supplied records, including response correctness where answer digests are available. They cannot regenerate a model forward or reproduce elapsed time. The [source packager](scripts/build_arxiv_bundle.sh) builds separate local source archives for the paper and supplement.

## Reading the evidence

There are three ways to count work here. A **cold assignment** is a single position's use of an absent expert. A **cold request** counts that expert once per layer and block, even when several positions select it. A **server miss** comes from the runtime's changing physical cache. Bytes derived from server counters include prompt processing and may be served from the operating system's cache.

### Fixed-input CPU replay

With DeepSeek-V4.1, 7,040 logical slots and width eight, holding each position's first-pass score fixed leaves little room to reduce requests. The [score certificate](benchmarks/results/verification_oracle.json) gives an offline optimum of 255,282 requests against 256,351 for the prefix rule. Changing the constraint changes the answer. At a fixed ceiling on mixture total variation, [crediting earlier loads](benchmarks/results/mixture_oracle.json) reduces the count from 353,701 to 320,261. These comparisons use the same original keys within each experiment. They measure neither throughput nor language quality.

### Full-model teacher forcing with simulated residency

A changed selection also changes later hidden states. On a separate WikiText-2 schedule, prefix recovery on top of a uniform penalty reduced perplexity by 2.56% relative to that penalty alone while changing the simulated cold union by less than 0.1%. Both policies had higher perplexity than the unmodified model. In another comparison, crediting earlier loads reduced requests and increased perplexity. See the [paired DeepSeek-V4.1 measurements](benchmarks/results/quality_summary.json) and [additional checkpoints](benchmarks/results/family_quality_summary.json). Compare token-level metrics within a checkpoint and a token schedule.

Separate paired 0.8.9 within-corpus controls evaluate math and code text using logical residency ([math and code](benchmarks/results/substitute_summary.json)).

### Live serving on Apple M2 Ultra

Warning: the patched oMLX 0.8.6 build required for controlled serving is missing after a host upgrade, so exact reruns need it. Preflight the runtime from its interpreter with `python3 scripts/check_serving_runtime.py --model-dir "$CHECKPOINT"`.

The benchmark uses one greedy stream at a time. Only the router changes during verification. Across [248 verifier calls with discarded inputs](benchmarks/results/verifier_calls.json), replaying a full-block sharing rule without those inputs changes an earlier expert selection in 63 calls. Prefix recovery has no such changes. In a separate [draft-length test](benchmarks/results/partition_summary.json) shortening drafts preserves 14 of 40 response fingerprints when the server resets reuse on every call and all 40 when it records purchases by committed position. Both variants have 38 correct answers per schedule.

**Serving rate and accuracy.** Each entry includes failures in total request time. Compare policies within a row. The final column gives the change from adding reuse, with a paired 95% interval over groups.

| Study | Tasks | Original | First pass | With reuse | Change in correct answers per minute |
|---|---:|---:|---:|---:|---:|
| [GSM8K with Uniform](benchmarks/results/counterbalanced_summary.json) | 288 | 3.84 | 5.57 | 5.46 | −0.11 [−0.37, +0.13] |
| [HumanEval with Uniform](benchmarks/results/code_summary.json) | 164 | 1.96 | 3.10 | 3.13 | +0.03 [−0.13, +0.19] |
| [GSM8K with Cache-Prior](benchmarks/results/prior_summary.json) | 192 | — | 4.48 | 4.59 | +0.11 [−0.08, +0.25] |

Uniform uses the current cache. The Cache-Prior adaptation uses a fixed logical roster and carries reuse across verifier calls. HumanEval uses the original tests under a local grader. The [analysis](benchmarks/results/task_rates.json) describes the randomization, output lengths and sensitivity to memory pressure. The trials do not establish higher successful task rates from reuse alone.

## Using the serving integration

For the packaged CLI on Apple Silicon, use Python 3.11 or newer. The package declares NumPy 1.26+ and MLX 0.24+. The controlled serving experiments used a local oMLX 0.8.6 build with MLX 0.32.5. Hook availability depends on the installed build. Live data loading also requires the matching checkpoint, tokenizer and datasets.

```bash
python3 -m pip install -e .
luckyroute --help
luckyroute install-omlx --check
luckyroute install-omlx --dry-run
luckyroute uninstall-omlx --dry-run
```

For stock `oMLX 0.8.9` installations, LuckyRoute ships a SHA-256-backed lossless Metal/I/O/MTP + LuckyRoute patch bundle (`luckyroute/_omlx089_patches/omlx089_bundle.json.gz`). To run accelerated `oMLX 0.8.9` **without modifying the installed Homebrew/site-packages tree** (recommended when another launcher or monkeypatch shares the same `oMLX 0.8.9` environment), launch via the `sys.meta_path` overlay:

```bash
PYTHONPATH=. /opt/homebrew/opt/omlx/libexec/bin/python3 -m luckyroute.omlx_accel_089 serve \
  --model-dir "$MODEL_DIR" --port 18011
```

On standalone hosts with no conflicting launcher, the same patch set can be inspected, installed reversibly with SHA-256 backups, or removed cleanly via `luckyroute install-omlx --accel --check`, `luckyroute install-omlx --accel`, and `luckyroute uninstall-omlx --accel`.

Use `--omlx-pkg-dir` if the CLI and server use different Python environments. The installer preserves an existing native bridge. Its optional shim exposes two entry points. `unsupported_by_shim` lists references the small shim would lack, even when the native installation already supplies them. A successful inspection or install alone cannot establish that a running model uses the router. The live experiment programs check activation markers and the resident-slot total.

Use [the quiet runner](scripts/quiet_gpu_runner.sh) for **every full-model benchmark**. It checks recent Darkbloom traffic, pauses the provider and watchdog, and restores them on exit. The [benchmark guide](docs/paper/CAMERA_READY_CHECKLIST.md) explains the isolated server settings, inputs, fresh output paths, when to resume and how to check the restored service. No live job is triggered by the CPU suite.

For a new checkpoint, inspect `luckyroute auto --help` first. Set `CHECKPOINT` to a local checkpoint containing `config.json` and `BUNDLE_DIR` to a fresh output directory. In a compatible environment, run the calibration workflow on the benchmark host with

```bash
bash scripts/quiet_gpu_runner.sh -- luckyroute auto \
  --model-dir "$CHECKPOINT" --resident-fraction 0.50 --out-dir "$BUNDLE_DIR"
```

Inspect the exported placement and per-layer capacities against the server's memory limits before using the launch command. Calibration can require the full checkpoint. A generated bundle does not validate model quality. The optional online controller, entropy gate and prefetch paths are research prototypes. The reference evaluations use explicit configurations and separate correctness checks.

## Code map

| Question | Reference implementation | Check |
|---|---|---|
| Which experts deserve a slot? | [Block counts](luckyroute/block_placement.py) and [discrete allocation](luckyroute/joint_allocator.py) | [Placement](benchmarks/results/block_placement_7040.json) and [grid audit](benchmarks/results/allocation_audit.json) |
| Which positions can reuse a load? | [Prefix recovery](luckyroute/verification.py) and [uniform recovery](luckyroute/uniform_reuse.py) | [Fixed-key replay](scripts/replay_verification.py) |
| Can delaying purchases help? | [Online covering](luckyroute/online_cover.py) | [Offline comparison and priorities](scripts/audit_online_cover.py) |
| How far can the mixture move? | [Parallel admission](luckyroute/mass_guard.py), [sequential admission](luckyroute/paid_guard.py), [subset selection](luckyroute/subset_guard.py) | [Metal parity](scripts/check_mass_metal.py) |
| How does the server apply these choices? | [Runtime](luckyroute/mass_runtime.py), [Metal](luckyroute/mass_metal.py), [logical masks](luckyroute/logical_routing.py) | [Serving study](scripts/bench_routing_state.py) and [scored requests](scripts/bench_numeric.py) |
| What happens after a rejected draft? | [Sequence updates](luckyroute/committed_routing.py), [Metal state](luckyroute/epoch_metal.py) and [cache replay](luckyroute/epoch_cache.py) | [Live verifier audit](scripts/audit_epochs.py) and [fixed-capacity comparison](scripts/replay_epoch_cache.py) |
| Do sibling proposals affect the retained path? | [Tree reference](luckyroute/_tree_path.py) and [Metal router](luckyroute/_burst_router_metal.py) | [Committed path replay](scripts/replay_tree_history.py) |
| How much CPU time does calibration take? | [Capacity controller](luckyroute/_online_router.py) and [threshold solvers](luckyroute/staging_utility.py) | Synthetic [updates](scripts/bench_online_capacity.py) and [cut timings](scripts/bench_staging_cut.py) |
| Can eligibility span several calls? | [Rolling rule](luckyroute/rolling_reuse.py) and [single-request binding](luckyroute/epoch_runtime.py) | [Renewal replay](scripts/replay_rolling.py) |
| How many cold IDs should survive? | [All capacities](luckyroute/pin_curve.py) and [priority rules](luckyroute/pin_priority.py) | [Exact offline curve](scripts/replay_pin_curve.py) and [layer allocation](scripts/audit_pin_priority.py) |
| What does slot protection cost? | [Loader hooks](luckyroute/pin_runtime.py) and [interval limits](luckyroute/interval_guard.py) | [Slot counts](benchmarks/results/pin_serving_summary.json) and [CPU replay](benchmarks/results/interval_guard.json) |
| Can another first pass use the same history? | [Cache-Prior adapter](luckyroute/prior_runtime.py) and [fused kernel](luckyroute/prior_metal.py) | [Scored control](benchmarks/results/prior_summary.json) |
| How should the server restore a roster? | [Strict restoration](luckyroute/strict_cache.py) and [random marking](luckyroute/marked_cache.py) | [Proofs and replay](docs/paper/strict_restoration.pdf) |
| How should weights change after substitution? | [Projection](luckyroute/mixture_projection.py) | [Coefficient study](scripts/replay_projection.py) |
| Which residents should the loader evict? | [Interval guard](luckyroute/interval_guard.py), [forecast](luckyroute/eviction_forecast.py) and [loader adapter](luckyroute/forecast_runtime.py) | [Recorded counter audit](scripts/summarize_pin_serving.py), [packing bound](scripts/audit_eviction_intervals.py) and [independent test](scripts/summarize_forecast_serving.py) |
| When should an expert be bought or prefetched? | [Prices](luckyroute/priced_reuse.py), [rounding](luckyroute/mass_rounding.py) and [wasted-read budget](luckyroute/prefetch_budget.py) | [Offline optimum](scripts/audit_priced_optimum.py) and [one-layer forecasts](scripts/audit_lookahead.py) |
| Can the router skip a forecast? | [Demand history](luckyroute/staging_admission.py) | [Projection costs](scripts/replay_staging_admission.py) and [window comparison](docs/LUCKYROUTE_METHODOLOGY_VNEXT.md#can-demand-history-avoid-unnecessary-projections) |
| Can a policy transfer? | [Local admission controller](luckyroute/policy_controller.py) and [prior selection](luckyroute/tie_transfer.py) | [Protocol and open deployment work](docs/RSI_ARCHITECTURE_SPEC.md) |

The repository also contains calibration and prefetch prototypes. The main serving study disables prefetch. Historical experiments used different model builds, layouts and protocols. The [archived-result audit](benchmarks/results/paper_audit.json) records which comparisons can be reconstructed.

## Native C99 FastCore and codebase slimming

Control-plane and simulation hot paths (`elastic_memory`, `_online_clique`, `elastic_topk`, `_dynamic_gates`, `safeopt_rsi`, `joint_allocator`, `prefill_coalescer`, `draft_io_pruner`) compile an on-demand ARM64/x86_64 C99 shared library from [luckyroute/_fastcore.c](luckyroute/_fastcore.c) into the user cache directory via [luckyroute/_fastcore.py](luckyroute/_fastcore.py) (`clang -O3 -mcpu=native -shared -fPIC`), with zero binary artifacts tracked in git and automatic pure-NumPy fallback when `LUCKYROUTE_DISABLE_FASTCORE=1` is set or no C compiler is available.

- **Codebase slimming:** `luckyroute/*.py` reduced from **42,050** to **20,998** lines (**−50.06%**) while keeping all **60** SHA-256-pinned paper/audit files byte-identical and passing **2,056** non-GPU tests plus `python3 scripts/verify_upstream_lossless.py` (`ALL_PASSED=True`).
- **Measured CPU speedups** (`python3 scripts/bench_fastcore_100x.py` & BEFORE-vs-AFTER baseline on Apple M2 Ultra): `elastic_memory` 4-profile sweep `2,613.97 ms -> 5.04–5.50 ms` (**468×–519×**), `CoActivationCliqueCache.step_token` (**12.3×**), `elastic_topk` 40-layer routing (`26.97 ms -> 4.07 ms`, **6.6×** vs baseline / **3.2×** C99 vs NumPy), `online_luckyroute` full Markov clique ablation (**6.2×** C99 vs fallback), `_dynamic_gates` 40-layer routing (**2.7×** vs baseline), and `safeopt_rsi` simulation (**2.6×** vs baseline). Hardware LLM decode throughput remains governed by unified memory bandwidth and Metal kernel execution.
- **Verification commands:**

```bash
python3 -m pytest -q tests/test_fastcore.py
python3 scripts/bench_fastcore_100x.py
LUCKYROUTE_DISABLE_FASTCORE=1 python3 -m pytest -q tests/test_fastcore.py
```

## License

[Apache License 2.0](LICENSE) applies to the repository code. Checkpoints, datasets and third-party runtimes have their own terms.
