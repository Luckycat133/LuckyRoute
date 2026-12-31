# Reproduction and submission checks

Run from the repository root. The [paper](luckyroute_paper.tex) and [supplement](luckyroute_supplement.tex) share [numerical tables](evidence.tex) generated from the checked reports. The follow-up on [policy transfer](../RSI_ARCHITECTURE_SPEC.md) is a separate research project.

## Check the supplied evidence on CPU

Use Python with NumPy and pytest. On macOS the grader tests also require psutil. The optional independent linear-program checks use SciPy. Install Tectonic separately for PDF verification. No checkpoint, GPU, service credentials, live endpoint, paid service or private trace directory is required for this path.

```bash
python3 -m pytest -q -m "not gpu"
bash scripts/reproduce_paper.sh --cpu-only
python3 scripts/verify_pricing_table.py
python3 scripts/paper_evidence.py --check
tectonic --keep-logs docs/paper/luckyroute_paper.tex
tectonic --keep-logs docs/paper/luckyroute_supplement.tex
tectonic --keep-logs docs/paper/credit_capacity.tex
tectonic --keep-logs docs/paper/online_controller.tex
python3 scripts/audit_unified_scenarios.py
bash scripts/build_arxiv_bundle.sh
```

The CPU script works in a temporary output directory. Independent [report generators](../../scripts/cpu_reports.py) run one at a time by default. On a machine with spare memory, use `LUCKYROUTE_REPLAY_JOBS=4 bash scripts/reproduce_paper.sh --cpu-only` to check four reports at once. Calibration, paper checks and typesetting stay outside this pool.

The script checks the archived inputs, recomputes statistics, solves the supplied finite optimization problems, compares tables and builds both manuscripts and the pricing, credit capacity and restoration notes when Tectonic is available. Inspect the logs for unresolved citations, missing glyphs and overfull boxes. The source packager checks an explicit allowlist, compiles the isolated sources and writes two archives under `dist/`. It never submits or uploads them.

| Evidence | What a CPU check can establish | What needs access to the model |
|---|---|---|
| [Forecast admission](../../benchmarks/results/staging_admission.json) | [Replay](../../scripts/replay_staging_admission.py) six windows with the previous forecast feature cleared after a skip. Check the fixed prices and wasted reads. | A live scheduler must measure the cost per projection and the fraction of transfers hidden. |
| [Online control and prefetch](online_controller.pdf) | Recalculate the simulated rates, verify both exact solvers on calibration data and check reported medians against [controller samples](../../benchmarks/results/capacity_updates.json) and [threshold fits](../../benchmarks/results/staging_cut_times.json). | Live prefetch overlap requires an instrumented runtime. CPU timing varies with host load. |
| [Placement](../../benchmarks/results/block_placement_7040.json) | Rank by supplied block counts and compare layouts under a fixed slot budget. | Recapture the original expert trajectories. |
| [Score floor](../../benchmarks/results/verification_oracle.json) and [mixture ceiling](../../benchmarks/results/mixture_oracle.json) | Re-solve the residual cases and per-row feasibility sets. | Reconstruct those choices from gate activations. |
| [Deferred purchases](../../benchmarks/results/deferred.json) | Recompute both rules on the exported residual blocks and enumerate the nested examples. | Check which blocks contain unpaid proposals and verify the full-stream digest. |
| [Online cover](../../benchmarks/results/online_cover.json) | Enumerate small set systems and all consequential priority orders on the supplied archive. | Check the same residual screen as for deferred purchases. |
| [Model quality](../../benchmarks/results/quality_summary.json) and [other checkpoints](../../benchmarks/results/family_quality_summary.json) | Recompute paired effects from equal-length spans and verify recorded controls. | Recompute the logits, gate weights, counts and native equality checks. |
| [Draft schedules](../../benchmarks/results/epochs_summary.json) | Reconstruct recovery for every recorded proposal and compare retained choices across draft limits. | Recapture the trace with the matching private verifier API. |
| [Repartitioning](../../benchmarks/results/partition_effects.json) | Hold the retained lists fixed and find the exact bounds on routing differences over all partitions with the observed counts and draft limits. | Uses the two recorded runs with committed groups. No new model calls. |
| [Scored schedule comparison](../../benchmarks/results/partition_summary.json) | Check the frozen questions, verifier geometry and paired agreement under both block definitions. | Regenerate the responses and fingerprints in four fresh processes. |
| [Startup](../../benchmarks/results/serving_initialization.json) | Rebuild the input ranking and fixed lists and compare excluded warm-up counts. | Recreate the physical state after warm-up and prefill. |
| [Repeated serving](../../benchmarks/results/routing_state_summary.json) | Verify the two run orders, prompt identities, stream digests and counters. | Measure performance and generate fresh streams. |
| [Scored serving](../../benchmarks/results/numeric_summary.json) | Check normalized predictions against the stored gold-answer digests and recompute paired statistics. | Run the policies on the indexed test questions. |
| [Counterbalanced confirmation](../../benchmarks/results/counterbalanced_summary.json) | Check the [frozen schedule](../../artifacts/counterbalanced_plan.json), rescore all 288 items, and enumerate 216 assignments. | Recreate the live slot outcomes with a fresh server per policy and group. |
| [Historical results](../../benchmarks/results/paper_audit.json) | Check arithmetic, task matching, splits and recorded input digests. | Recreate the historical models and runtime configurations. |

The plots use [a deterministic plotting script](../../scripts/plot_verification.py) and the checked reports. To inspect a new rendering without changing submitted figures, run `python3 scripts/plot_verification.py --output-dir dist/plot-review` in an environment with Matplotlib. When updating results, inspect the new producer output and regenerate tables with `python3 scripts/paper_evidence.py --write` only after reconciling differences. A changed fingerprint means the submitted computation and the new one may differ.

## Rerun a live experiment

Before running any live command below, run `python3 scripts/check_serving_runtime.py --model-dir "$CHECKPOINT"` using the service Python interpreter and pass a single checkpoint directory rather than a parent directory. This CPU preflight checks four historical source digests (absent from stock oMLX), installed packages and three checkpoint metadata files. Replacing the locally patched oMLX 0.8.6 environment with an upgrade blocked exact reruns, and digest checks do not rebuild that environment, although reanalysis from archived evidence remains possible.

The following commands are for an Apple Silicon host with the matching oMLX hooks, locally available checkpoints, MLX, datasets and the indicated local Arrow files. The models, tokenizers and evaluation datasets are separate dependencies. Use an isolated environment matching the recorded versions. Qwen4-35B-A3B requires checkpoint-supplied tokenizer code. Review that code locally before running the corresponding loader. The largest model needs physical expert offloading. Loading several large models concurrently invalidates the memory conditions.

The quiet runner is specific to the benchmark host. Use it for each full-model invocation. It checks recent Darkbloom orders and the reserved ports, unloads the watchdog before the provider, then restores both on exit. Do not bypass its refusal when traffic is high. Check free memory, swap and competing work first. After each run verify that the daemon is running, both launch agents are loaded and no benchmark process remains on the ports. A successful server startup establishes neither correct routing nor a complete result.

Set `MODEL_ROOT` to the local checkpoint directory, `WIKI_TEST` to the WikiText-2 raw test Arrow file and `GSM_TEST` to the GSM8K main test Arrow file. Use the Python executable of the serving environment. These examples write to a fresh directory and retain the published calibration inputs.

```bash
export OMLX_V41_HOT_INIT_K=168 OMLX_V41_HOT_INIT_ASYNC=0
export OMLX_V41_PREFETCH_MODE=off OMLX_HOTROUTE_PROFILE=off
RUN_DIR="$(mktemp -d)"
python3 scripts/bench_routing_state.py
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_routing_state.py \
  --live --model-dir "$MODEL_ROOT" --out "$RUN_DIR/routing_state.json"
python3 scripts/summarize_routing_state.py --input "$RUN_DIR/routing_state.json" \
  --out "$RUN_DIR/repeated_summary.json"
```

The startup ranking and the fixed routing lists have different sources. Each server gets a private [initialization file](../../scripts/bench_vnext_e2e.py) generated from native selection counts on 10,240 training positions. The loader requests up to 168 experts per layer, or 6,280 across the 40 layer capacities. Initialization is synchronous and write-back is disabled. Changing the server's base directory alone leaves the engine's ordinary heat file shared. The benchmark checks the digest after shutdown and records the excluded warm-up separately. Neither a matching digest nor identical counters establish that all physical slots or file system caches are identical.

The [fixed lists for serving](../../artifacts/serving_probe.npz) use 24 **training** questions and a synchronous observer. Across 3,511 batched gate positions, token and block rankings differ in 117 of the 7,040 selected IDs counted per layer. The observer excludes the separate scalar hook. The [earlier probe](../../artifacts/numeric_pilot.npz) remains an input to the archived transfer study. The two probes use the same questions but have different counts. Do not swap the files. To repeat calibration separately, set `GSM_TRAIN` to the local training Arrow file and run

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/calibrate_numeric.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TRAIN" \
  --out "$RUN_DIR/serving_probe.npz"
```

The timed runs use the published serving lists without the observer. Each of two halves uses 64 distinct **test** questions and a fresh server per arm. Both halves are required. No question is excluded based on outcome or completion length.

```bash
for half in 0 1; do
  bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_numeric.py \
    --live --model-dir "$MODEL_ROOT" --phase "$half" --arrow "$GSM_TEST" \
    --out "$RUN_DIR/numeric_half_$half.json" || break
done
python3 scripts/summarize_numeric.py --first "$RUN_DIR/numeric_half_0.json" \
  --second "$RUN_DIR/numeric_half_1.json" --out "$RUN_DIR/arithmetic.json"
```

For either serving program, `--max-arms 1` stops at a clean server boundary. Continue the same command with `--resume` only when the specified file contains completed arms from an unfinished run. A failed partial arm must start again from a fresh process. Changes to the model, policy, runtime or prompts require a new output file. Log the server order and swap usage even when a trial fails.

The confirmation uses both reference halves in the same results directory, the same serving calibration and 288 different test items. The program checks the sample and order against the archived plan before running. Each group has three server runs. To pause after a group, pass `--max-blocks 1` and continue with `--resume`. Once complete, run the summary without `--partial`. An early progress check reports only the number of validated runs.

```bash
python3 scripts/bench_counterbalanced.py --arrow "$GSM_TEST"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_counterbalanced.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" \
  --out "$RUN_DIR/counterbalanced_live.json"
python3 scripts/summarize_counterbalanced.py --directory "$RUN_DIR" \
  --out "$RUN_DIR/counterbalanced_summary.json"
```

### Sensitivity to the output cap

PROSPECTIVE only, with no measured results. The [longer-budget plan](../../artifacts/budget_plan.json) binds the original 448-token archive by digest. The new study uses all 288 questions, with both policies in the same relative order. It doubles the limit to 896 and regenerates each response from scratch. The report always uses the supplied 448-token run as its reference. Preserve it in place. The output directory must contain the two validated arithmetic halves. The [comparison](../../scripts/summarize_budget.py) follows graded outcomes and stream digests. It does not pool times from the two budgets.

```bash
python3 scripts/bench_budget.py --arrow "$GSM_TEST"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_budget.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/budget_live.json"
python3 scripts/summarize_budget.py --directory "$RUN_DIR" --out "$RUN_DIR/budget_summary.json"
```

Use `--max-blocks 3` for shorter sessions. Add `--resume` after the first one and keep the same output file.


### Testing a different first pass

The range-based control reuses the [earlier calibration](../../artifacts/cache_reference.npz) and the fixed block-frequency mask from the arithmetic training set. It changes the verifier only. The three policies share the same calibrated bonus and reduction order. The [plan](../../artifacts/prior_serving_plan.json) includes two separate pilot questions and twelve groups of sixteen scored questions. The loader and checkpoint fingerprints must match the partition study. The device check uses synthetic inputs.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_prior_metal.py \
  --out "$RUN_DIR/prior_metal.json"
python3 scripts/check_recovery_records.py prior --directory "$RUN_DIR"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_prior_serving.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/prior_pilot.json"
python3 scripts/summarize_prior_serving.py --pilot --input "$RUN_DIR/prior_pilot.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_prior_serving.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/prior_serving.json"
python3 scripts/summarize_prior_serving.py --input "$RUN_DIR/prior_serving.json" \
  --out "$RUN_DIR/prior_summary.json"
```

For a shorter window use `--max-blocks 2`. On subsequent runs append `--resume` and keep the same path. Use separate output files for pilot and scored runs.

### Scoring the programming tasks

Set `HUMANEVAL_TEST` to the local original HumanEval test Arrow file. Use the same results directory as both arithmetic halves. This study is separate from the historical programming runs. One completion is generated for each of 164 tasks per policy. The [frozen plan](../../artifacts/code_plan.json) records the official problem, harness, reference and entry-point hashes. No program or prompt text appears in the result files.

The [grader](../../benchmarks/code_judge.py) needs macOS, the system sandbox interface and `psutil`. It fails if isolation cannot be established. It starts a fresh child with a deny-by-default profile before reading each submission. The child checks file and socket restrictions. The OS interface is deprecated and may be unavailable on a different machine. Do not replace it with ordinary subprocess execution. Use only trusted local reference tests. The CPU report rechecks verdict consistency and service counters. It cannot recover generated code from the recorded digests.

```bash
python3 scripts/bench_code.py --check-references --arrow "$HUMANEVAL_TEST"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_code.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$HUMANEVAL_TEST" \
  --out "$RUN_DIR/code_live.json"
python3 scripts/summarize_code.py --directory "$RUN_DIR" \
  --out "$RUN_DIR/code_summary.json"
```

Confirm that all reference completions pass before timing. The programming study uses the same group-boundary restart options as the arithmetic confirmation. Its 13- and 14-task group sizes require recomputing the total number of tasks in each bootstrap draw.

After the three counterbalanced studies and both arithmetic halves are complete, run `python3 scripts/audit_task_rates.py --directory "$RUN_DIR" --out "$RUN_DIR/task_rates.json"`. It reconstructs every task-rate contrast, repeats the calculation after removing each group and reports a retrospective Holm adjustment for the three designated rate tests. The deletion range describes sensitivity to a group. It is separate from sampling uncertainty.

### Sensitivity to additional programming tests

PROSPECTIVE only, with no measured results.

This [paired grading plan](../../artifacts/code_checks_plan.json) compares a new set of completions with the **archived** [timed run](../../benchmarks/results/code_live.json). It binds that file byte for byte. Leave it intact when writing new measurements to `RUN_DIR`. Set `HUMANEVAL_PLUS` to the Arrow file for the test split of [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus/tree/d32357cf319e50e9c8d8dab5ea876c72b0fd321b). Use the original HumanEval file for prompts. Keep the two arithmetic halves in the results directory. The archive omits generated programs.

```bash
python3 scripts/bench_code_checks.py --check-references \
  --arrow "$HUMANEVAL_TEST" --expanded "$HUMANEVAL_PLUS"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_code_checks.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$HUMANEVAL_TEST" \
  --expanded "$HUMANEVAL_PLUS" --out "$RUN_DIR/code_checks_live.json"
python3 scripts/summarize_code_checks.py --directory "$RUN_DIR" \
  --out "$RUN_DIR/code_checks_summary.json"
```

The [worker](../../benchmarks/extended_judge.py) loads NumPy for the additional tests. Candidate imports remain restricted. Each suite gets a positive and a negative control on each task. The reference for task 139 exceeded the original five CPU seconds while computing large integer products. All additional tests use 30 CPU seconds and a 45-second wall limit. The original tests keep the five and eight second limits. Both workers retain the same memory and OS restrictions. Task 32 has a defective call in the cached test field. Its in-memory correction follows the [EvalPlus residual check](https://github.com/evalplus/evalplus/blob/master/evalplus/eval/__init__.py) with the same tolerance. The report also excludes the item from both suites as a sensitivity check. This local grader does not reproduce the official EvalPlus harness. No timings from regeneration enter the main comparison.


### Recomputing the full-model comparisons

The three main DeepSeek-V4.1 teacher-forced comparisons run one at a time. Set `CHECKPOINT` to the specific DeepSeek-V4.1 model directory.

```bash
for study in verification_quality matched_quality reference_quality; do
  bash scripts/quiet_gpu_runner.sh -- python3 -u "benchmarks/$study.py" \
    --live --model "$CHECKPOINT" --arrow "$WIKI_TEST" \
    --out "$RUN_DIR/$study.json" || break
done
python3 scripts/summarize_quality.py --primary "$RUN_DIR/verification_quality.json" \
  --matched "$RUN_DIR/matched_quality.json" --reference "$RUN_DIR/reference_quality.json" \
  --out "$RUN_DIR/quality.json"
```

The additional checkpoints are evaluated in separate processes. The short command keys select the Qwen4-35B-A3B, NemoChonk-Nano-95B and GLM-5.3-Flash loaders in that order.

```bash
for family in qwen4 nano95 glm53; do
  bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/family_quality.py "$family" \
    --live --model-dir "$MODEL_ROOT" --arrow "$WIKI_TEST" \
    --output-dir "$RUN_DIR/families" || break
done
python3 scripts/summarize_family_quality.py --directory "$RUN_DIR/families" \
  --out "$RUN_DIR/families.json"
```

### Transferring a fixed rule to mathematics and programming text

For the [grouped text comparison](../../artifacts/substitute_plan.json), set `MATH_TEST` to the [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79afhttps://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) test Arrow file and `MBPP_TEST` to the [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus/tree/b2d74c91837c3f2a20c1299https://huggingface.co/datasets/evalplus/mbppplus/tree/b2d74c91837c3f2a20c1299ae98133cbe7cfa077) test Arrow file. Use `CHECKPOINT` for the DeepSeek-V4.1 model directory. The first command tokenizes locally with the checkpoint's tokenizer and no added special tokens. It checks the data order, groups and token hashes without loading model weights. The second uses a private expert ranking and full forward passes. Both corpora contain questions and reference answers. The metric is next-token prediction on these texts.

CPU-only archival reanalysis using `python3 scripts/summarize_substitutes.py --recorded-runtime` applies only to a byte-locked archive on oMLX 0.8.9, with all within-study controls on the same oMLX 0.8.9 build and separate GPU teacher forcing with simulated residency. Do not make cross-build comparisons, and never assume oMLX 0.8.9 can summarize arbitrary new runs. The fresh-run commands below are historical-stack version-gated examples.

```bash
python3 benchmarks/substitute_quality.py --model "$CHECKPOINT" \
  --math "$MATH_TEST" --code "$MBPP_TEST"
bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/substitute_quality.py \
  --live --model "$CHECKPOINT" --math "$MATH_TEST" --code "$MBPP_TEST" \
  --out "$RUN_DIR/substitute_quality.json"
python3 scripts/summarize_substitutes.py --input "$RUN_DIR/substitute_quality.json" \
  --out "$RUN_DIR/substitute_summary.json"
```


### Controls for expert order, suffixes and routing cost

Use the same checkpoint and Arrow file throughout. The comparison of within-set order and recovery shares its inputs with the first price comparison in the [follow-up](../LUCKYROUTE_METHODOLOGY_VNEXT.md). It has a separate token schedule from the other main tables.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/priced_quality.py \
  --live --model "$CHECKPOINT" --arrow "$WIKI_TEST" \
  --out "$RUN_DIR/priced_quality.json"
python3 scripts/summarize_priced.py --input "$RUN_DIR/priced_quality.json" \
  --out "$RUN_DIR/priced_quality_summary.json"

bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/suffix_quality.py \
  --live --model "$CHECKPOINT" --arrow "$WIKI_TEST" \
  --out "$RUN_DIR/suffix_quality.json"
python3 scripts/summarize_suffix.py --report "$RUN_DIR/suffix_quality.json" \
  --out "$RUN_DIR/suffix_summary.json"

bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/capture_suffix_calls.py \
  --live --model-dir "$MODEL_ROOT" --out "$RUN_DIR/verifier_calls.npz"
python3 scripts/audit_suffix_calls.py --archive "$RUN_DIR/verifier_calls.npz" \
  --out "$RUN_DIR/verifier_calls.json"
```

The call observer runs in an isolated server with one stream. It saves integer shortlists, cycle counts and request metadata. The host copies invalidate timings. Replay checks the logged prefix policy before removing unretained draft inputs. Alternative choices use the same layer inputs and masks, so they cannot measure changes to logits or acceptance. The observer requires the same verifier interface as the run recorded in the archive.

A separate verifier comparison changes the maximum number of drafts while keeping the logical roster fixed. Each of the four arms runs in a separate process. The archive includes all verification rows, the retained length, and rolling input fingerprints per retained position. Compare final choices on the common input prefix only. The [cache comparison](../LUCKYROUTE_METHODOLOGY_VNEXT.md#retain-previous-purchases-at-fixed-capacity) is a CPU simulation on these same lists.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_epoch_metal.py \
  --out "$RUN_DIR/epoch_metal.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/capture_epochs.py \
  --live --directory "$RUN_DIR" --model-dir "$MODEL_ROOT"
python3 scripts/audit_epochs.py --directory "$RUN_DIR" --out "$RUN_DIR/epochs_summary.json"
python3 scripts/audit_partition_effects.py --directory "$RUN_DIR" --out "$RUN_DIR/partition_effects.json"
python3 scripts/replay_epoch_cache.py --directory "$RUN_DIR" --out "$RUN_DIR/epoch_cache.json"
python3 scripts/replay_cache_restore.py --directory "$RUN_DIR" --out "$RUN_DIR/cache_restore.json"
python3 scripts/replay_strict_cache.py --directory "$RUN_DIR" --out "$RUN_DIR/strict_cache.json"
python3 scripts/replay_marked_cache.py --directory "$RUN_DIR" --out "$RUN_DIR/marked_cache.json"
python3 scripts/replay_rolling.py --directory "$RUN_DIR" --out "$RUN_DIR/rolling.json"
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_rolling_metal.py \
  --out "$RUN_DIR/rolling_metal.json"
```

The [scored schedule comparison](../../artifacts/partition_plan.json) reserves another 40 questions outside the first two timed arithmetic studies. It holds the logical roster fixed, compares ordinary and shortened drafts, and counts responses with equal text digests, stop status and output length. Each arm runs in its own server. The hook records proposed, verified and committed input counts and the source of the proposal. Do not interpret the service counters as timing evidence. This run uses the archived training probe and the original Arrow file. It does not read results from the timed studies.
The scored fixed-width adapters clip before constructing the verifier input. Context copies can offer more tokens than the draft head. For each scored invocation the proposal log uses the low seven bits for the original width including the anchor and the high bit for a context copy. The partition log records the actual width and the retained input count in separate nibbles. In the physical study the binary trace supplies these two counts. The offline readers check both logs against the verifier cycles and reported token counts.

```bash
python3 scripts/bench_partition_tasks.py --arrow "$GSM_TEST"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_partition_tasks.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" \
  --out "$RUN_DIR/partition_tasks.json"
python3 scripts/summarize_partition_tasks.py --input "$RUN_DIR/partition_tasks.json" \
  --out "$RUN_DIR/partition_summary.json"
```

To continue an incomplete file, supply `--resume` with the same output path and configuration. A `.unverified` file records an arm that failed validation. The runner never resumes from it or merges it automatically.

For the suffix comparison the [input plan](../../artifacts/suffix_plan.json) binds the retained prefixes and the two substitutions per passage to the tokenizer used in the initial study. A restart with `--resume` recovers only complete paired passages. Use `--max-spans` to limit each invocation, then omit `--partial` on the last summary. The model evaluates contexts of the same length and resets sequence state for every input. The experiment has no draft generator.

The router microbenchmark requires a private capture of gate scores, the corresponding selection keys and the checkpoint's 40-by-384 float32 bias array saved as `GATE_BIAS` in NumPy format. To obtain the capture, add `--capture "$RUN_DIR/gates"` to the initial `verification_quality.py` command before running it. This writes about 960 MiB of intermediate arrays. It is unnecessary for checking the supplied timing summary.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 scripts/bench_dispatch.py \
  --live --capture "$RUN_DIR/gates" --bias "$GATE_BIAS" \
  --report "$RUN_DIR/dispatch.json" --out "$RUN_DIR/dispatch_summary.json"
python3 scripts/bench_dispatch.py --report "$RUN_DIR/dispatch.json"
```

The timing protocol reuses the captured inputs, checks ordered IDs and normalized weights, then measures wall time to submit and synchronize the MLX calls. It excludes model execution and transfers. The CPU summary checks the call count, the order of every timing block, and the implementation fingerprints before recomputing the paired differences.

The same private capture lets us audit the screen for deferred purchases. Export all cases with a proposal still unpaid before a later row. The extraction validates the digest of the full keys and masks against the reference. Compare the resulting report, including counts for the unexported blocks, with the [archived report](../../benchmarks/results/deferred.json). The online audit below reads the repository's compressed residuals and enumerates priorities. It needs no model or private capture.

```bash
python3 scripts/audit_deferred.py --keys "$RUN_DIR/gates/keys.npy" \
  --archive "$RUN_DIR/deferred_choices.npz" --out "$RUN_DIR/deferred.json"
python3 scripts/audit_online_cover.py --out "$RUN_DIR/online_cover.json"
```

### Recomputing the sequential calibration curve

The [compact inputs](../../artifacts/paid_curve_inputs.npz) retain only block-local identities and ordered mixing scores. The [audit](../../scripts/audit_paid_curve.py) refines threshold intervals within each block, merges the cost changes and verifies all 87 earlier calibration counts and the original full-trace count. Its transfer check uses the independently archived 64-position prefixes. To reconstruct the compact archive from the original gate capture, run the second command instead of the first. The export checks that all intervals and costs agree before and after compression.

```bash
python3 scripts/audit_paid_curve.py --out "$RUN_DIR/paid_curve.json"
python3 scripts/audit_paid_curve.py --capture "$RUN_DIR/gates" \
  --archive "$RUN_DIR/paid_curve_inputs.npz" --out "$RUN_DIR/paid_curve_fresh.json"
```

The archive digest identifies a particular container. Compare decoded arrays and the reported step-function digests across NumPy versions. The fitted value from this retrospective replay is separate from the grid value used in the original full-model measurements.

### Following physical replacement

The [capacity study](credit_capacity.pdf) replays the recorded schedules, checks the device implementation on synthetic inputs and observes a separate [serving plan](../../artifacts/pin_serving_plan.json). The serving adapter records integer expert IDs and victims. Its server times are excluded. The loader and model metadata are checked against the published draft-schedule experiment. Keep pilot and scored files separate. Use `--max-blocks 1` and resume at group boundaries for shorter windows.

```bash
python3 scripts/replay_pin_curve.py --directory "$RUN_DIR" --out "$RUN_DIR/pin_curve.json"
python3 scripts/audit_pin_priority.py --directory "$RUN_DIR" --out "$RUN_DIR/pin_priority.json"
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_pin_metal.py \
  --out "$RUN_DIR/pin_metal.json"
python3 scripts/check_recovery_records.py pin --directory "$RUN_DIR"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_pin_serving.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/pin_pilot.zip"
python3 scripts/summarize_pin_serving.py --pilot --input "$RUN_DIR/pin_pilot.zip"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_pin_serving.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/pin_serving.zip"
python3 scripts/summarize_pin_serving.py --input "$RUN_DIR/pin_serving.zip" \
  --out "$RUN_DIR/pin_serving_summary.json"
python3 scripts/replay_interval_guard.py --input "$RUN_DIR/pin_serving.zip" \
  --out "$RUN_DIR/interval_guard.json"
python3 scripts/replay_eviction_forecast.py --input "$RUN_DIR/pin_serving.zip" \
  --calibration "$RUN_DIR/epochs_epoch.npz" --out "$RUN_DIR/eviction_forecast.json"
python3 scripts/audit_eviction_intervals.py --input "$RUN_DIR/pin_serving.zip" \
  --calibration "$RUN_DIR/epochs_epoch.npz" --out "$RUN_DIR/eviction_intervals.json"
```

These three replays hold the ordinary arm's demands and observed reference decisions fixed. The forecast fits a table on the eight separate prompt traces. None of the replays measures execution time.

The [independent test](../../artifacts/forecast_serving_plan.json) scores 72 other questions after two separate pilot questions. It uses the **archived** calibration trace and its frozen forecast for all runs. For every scored call, the auditor verifies the exact victim order of both ranked policies.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_forecast_serving.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/forecast_pilot.zip"
python3 scripts/summarize_forecast_serving.py --pilot --input "$RUN_DIR/forecast_pilot.zip"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_forecast_serving.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/forecast_serving.zip"
python3 scripts/summarize_forecast_serving.py --input "$RUN_DIR/forecast_serving.zip" \
  --out "$RUN_DIR/forecast_serving_summary.json"
python3 scripts/replay_eviction_duration.py --fit --training "$RUN_DIR/pin_serving.zip" \
  --out "$RUN_DIR/duration_table.json"
python3 scripts/replay_eviction_duration.py --training "$RUN_DIR/pin_serving.zip" \
  --input "$RUN_DIR/forecast_serving.zip" --table "$RUN_DIR/duration_table.json" \
  --out "$RUN_DIR/eviction_duration.json"
python3 scripts/audit_unit_displacement.py --protection "$RUN_DIR/pin_serving.zip" \
  --forecast "$RUN_DIR/forecast_serving.zip" --out "$RUN_DIR/unit_displacement.json"
```

The [timing study](../../artifacts/ranked_serving_plan.json) uses 216 separate questions and two more for the pilot. The timing implementation replaces tuple comparisons with packed integer keys. Check every ranked eviction on the instrumented records before collecting timed data. The timed runs record counters and route digests in place of a full slot trace. The main contrast includes every request in the timing study.

```bash
python3 scripts/audit_rank_equivalence.py --input "$RUN_DIR/forecast_serving.zip" \
  --out "$RUN_DIR/rank_equivalence.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_ranked_serving.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/ranked_pilot.json"
python3 scripts/summarize_ranked_serving.py --pilot --input "$RUN_DIR/ranked_pilot.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_ranked_serving.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/ranked_serving.json"
python3 scripts/summarize_ranked_serving.py --input "$RUN_DIR/ranked_serving.json" \
  --out "$RUN_DIR/ranked_summary.json"
python3 scripts/audit_rank_positions.py --input "$RUN_DIR/ranked_serving.json" --out "$RUN_DIR/rank_positions.json"
```


The [survivor priority experiment](../../artifacts/victim_order_plan.json) uses a separate sample of 21 questions and two for pilot checks. The server runs ordinary replacement only. The process records a short list of eviction candidates from each layer. Replay the candidate prices on CPU after capture. Exclude request timing from this experiment.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_victim_order.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/priority_pilot.zip"
python3 scripts/summarize_victim_order.py --pilot --input "$RUN_DIR/priority_pilot.zip"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_victim_order.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/victim_order.zip"
python3 scripts/summarize_victim_order.py --input "$RUN_DIR/victim_order.zip" \
  --out "$RUN_DIR/victim_order_summary.json"
```

After the thirteen sets of serving runs, check all 325 excluded warm-ups.

```bash
python3 scripts/audit_serving_start.py --directory "$RUN_DIR" \
  --archive "$RUN_DIR/pin_serving.zip" --forecast "$RUN_DIR/forecast_serving.zip" \
  --priority "$RUN_DIR/victim_order.zip" --out "$RUN_DIR/serving_initialization.json"
```

### Testing rolling reuse on text

The [passage plan](../../artifacts/rolling_plan.json) reserves 16 passages for a full-model comparison. Set `CHECKPOINT` to the DeepSeek-V4.1 model directory under `MODEL_ROOT`. The archive stores demands for subsequent CPU replay. The comparison uses a simulated resident mask, even when the forward passes run on the GPU.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/rolling_quality.py \
  --live --model "$CHECKPOINT" --arrow "$WIKI_TEST" \
  --archive "$RUN_DIR/rolling_demand.npz" --out "$RUN_DIR/rolling_quality.json"
python3 scripts/summarize_rolling.py --input "$RUN_DIR/rolling_quality.json" \
  --archive "$RUN_DIR/rolling_demand.npz" --out "$RUN_DIR/rolling_summary.json"
```

## Before submitting

- Confirm the chosen venue's current page limits, template, citation style, anonymization, ethics, artifact rules and policy on AI-assisted work. The local two-column layout is a working research format. A successful compile does not establish venue eligibility.
- Retain the disclosure of assistance in design, code, experiments, figures and drafting. Human authors must verify the claims and sources, take responsibility for the text and determine whether the venue permits this level of assistance. The [OSDI call](https://www.usenix.org/conference/osdi27/call-for-papers) and the [ATC call](https://atc.sigops.org/2027/call-for-papers/) restrict extensive AI drafting. Review the [EuroSys call](https://2027.eurosys.org/cfp) and the applicable policies for the actual submission cycle.
- Check both PDFs and unpacked source bundles for identifying text, annotations, author metadata, private paths and hidden links. Keep identified repository URLs, service logs, local model files and raw trajectories out of the anonymous submission.
- Verify the dataset and model usage conditions before sharing any additional files. Publish only the intended source, derived statistics and appropriately licensed assets. No submission, artifact release or public upload is part of this checklist.
