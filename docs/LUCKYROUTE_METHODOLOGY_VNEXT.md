# Routing from committed history

An adaptive router has to answer three separate questions. Which prior should initialize the local expert set? When may the router change that set? Does the change save physical work without unacceptable loss? The first two can be addressed in trace replay. The third needs paired model outputs and a serving experiment.

The [controller specification](RSI_ARCHITECTURE_SPEC.md) covers projection onto local limits, nomination, held-out replay and rollback. This document describes candidate algorithms and their evidence. All model measurements here use one host. None demonstrates a transfer between machines.

## Decisions for an implementation

| Goal | Candidate to try first | Required check |
|---|---|---|
| Stable routing after a rejection | Per-sequence epochs and one accepted length for every layer | Compare accepted IDs, masks and order under different call boundaries. |
| Discard branches of a draft tree | [Limit reuse to ancestors](#what-survives-pruning-a-tree) and commit the selected path | Replay each retained path independently and compare ordered IDs and masks. |
| Preserve native choices at limited capacity | Compare [distinct cold IDs](paper/credit_capacity.pdf) with a rolling time window | Count omitted IDs on retained rows and cache admissions including rejected work. |
| Keep some credited weights resident | [Limit the cost](#limit-the-cost-of-optional-protection) against the ordinary loader and [estimate which residents will return](#protect-residents-with-a-high-probability-of-reuse) | Include displaced residents in the limit. Record prefill and later questions separately. |
| Restore a committed roster | Use the [ordered spare slots](paper/strict_restoration.pdf) when membership is compulsory | Price admissions and repairs together. Compare against an offline policy with the same obligation. |
| Reduce weight loads at a fixed mixture ceiling | Compare a static local roster with conservative updates and sorted omission | Replay mandatory admission. Count changes, actual requested IDs and vocabulary loss. |
| Replace a hard ceiling with a price | Start with past purchases and an occurrence table | Check the price objective against hindsight, then recalibrate at equal pilot requests for the full forward pass. |
| Reuse a source profile | Screen coverage and fit the weight on the local probe | Reserve disjoint local data for evaluation and keep an incumbent for rollback. |
| Hide demand transfers | Reserve a bounded number of guesses in a separate buffer | Compare with putting those slots in the persistent cache. Measure actual on-time completions before enabling. |

The [paper](paper/luckyroute_paper.pdf) shows how visibility within a verifier call changes routing. A shorter call can change the same decision by resetting the set of eligible experts. The first implementation target here is a per-sequence history indexed by committed inputs, paired with a physical replacement rule that accounts for every read. A discarded draft may affect the cache even though it must never enter the committed prefix.

**Current decision.** Keep the new controller experimental. Separate live GPU timing from the 72-question instrumented sample and from CPU replay studies, and keep Roster distinct from Ordinary. In the 216-task timed sample, Forecast cuts 12.2% of verifier misses and 0.31% of whole-request misses, with total time ratio 0.9844 (paired group bootstrap 95% interval [0.9657, 1.0035], p = 48/216 under no direct or carryover sharp null conditioning on Roster slots and order counts), 201 correct completions and 9 capped outputs per arm, and 216/216 matching response hashes. At a fixed roster, changing the draft schedule preserved all 40 response fingerprints with committed groups, compared with 14 when restarting eligibility on every call. The [scored comparison](#test-stability-at-natural-stopping-points) isolates repeatability. In [96 more questions](#protect-credits-in-the-loader), compulsory protection eliminated 1,072 credit misses but increased other verifier misses by 1,122. Keep credits independent of physical residency. In [CPU replay](#protect-residents-with-a-high-probability-of-reuse) a guarded eight-call forecast saved 1,205 of 90,414 loads. With the same starting caches, demands and limit of 16, the [certified offline optimum](#which-saved-loads-are-actually-attainable) saved 7,540. A simpler predictor without a guard saved 12,114 but gives up the interval guarantee. Updating the roster, changing the mixture and adding prefetch are separate interventions. Each needs its own control before combining them.

**Evidence.** Sections on calibration, certificates, oracle costs and cache replacement use CPU replay. A teacher-forced experiment runs the model on an Apple M2 Ultra and uses a simulated mask when making routing decisions. Its perplexity and full-vocabulary divergence are model measurements. The number of experts absent from a mask is an accounting result. An instrumented server study separately checks actual verifier inputs and acceptance. Host reads in that experiment preclude timing claims.

### Reading paths
- For replacement, distinguish [live protection](#protect-credits-in-the-loader), [predicted reuse](#protect-residents-with-a-high-probability-of-reuse) and the [offline bound](#bound-the-savings-under-a-shared-interval-limit).
- To change the mixture itself, separate [selection from coefficient recovery](#change-the-coefficients-after-choosing-the-experts).
- For the serving path, start with [costs](#what-counts-as-reuse), [committed state](#commit-decisions-by-sequence-position) and the [fixed-mask verifier](#crossing-verifier-calls-with-a-fixed-mask). Check [physical replacement](#account-for-the-physical-working-set) before enabling an update.
- For a new workload, use the [local probe](#fit-the-prior-on-an-independent-probe) and [substitution rules](#which-experts-should-survive-a-substitution). The [controller specification](RSI_ARCHITECTURE_SPEC.md) includes selection and rollback criteria.
- For pricing, use the [technical note](paper/online_pricing.pdf) for the proofs, [measured costs](#charging-a-price-for-a-first-use) for the tradeoffs, and the [continuation experiment](#do-continuation-estimates-help-on-new-inputs) for comparisons against simple rules.
- For prefetching, inspect the [reservation model](#can-a-spare-slot-cover-the-next-layers-misses) and the [cost of forecast admission](#can-demand-history-avoid-unnecessary-projections). Compare the guesses against keeping the same slots in the persistent cache.
- For staging audits and proofs, see [staging pacing](#staging-pacing-and-sparse-projection-audit) and [sparse projection](#sparse-projection-proof).

- Compare [transfer to new windows](#do-the-forecasts-transfer-to-mathematics-and-programming-text), [projection costs](#when-is-a-projection-worth-its-cost) and [a per-window loss limit](#how-much-can-the-policy-lose-before-it-stops).

## What counts as reuse?

Consider one layer with $E$ routed experts and $C$ slots. The native top-$k$ set $X_t$ comes from unpenalized keys at the current position's inputs. The modified router selects $Y_t$. Let $H_b$ denote logical eligibility for epoch $b$ and $R_b$ the physical set before it is served. With $D_b=\bigcup_{t\in b}Y_t$, report four counts separately.

| Quantity | Formula | Interpretation |
|---|---|---|
| Initial-mask misses | $\sum_b \lvert D_b\setminus H_0\rvert$ | Cost against the original ranking, ignoring changes. |
| Moving-mask misses | $\sum_b \lvert D_b\setminus H_b\rvert$ | What the router calls cold at the current decision. |
| Roster changes | $\sum_{b>0}\lvert H_b\setminus H_{b-1}\rvert$ | Entries that become eligible, including unused entries. |
| Simulated loads | $\sum_b \lvert D_b\setminus R_b\rvert$ | Misses under a specified admission and eviction algorithm. |

A logical entry need not be physically loaded. Conversely, a physically present expert may be outside the logical roster. Promoting an ID is a numerical decision. Only the physical lookup can authorize a memory read. A static roster that counts misses without admitting replacements implicitly assumes that the missing weights can be streamed without consuming a persistent slot. We never compare its count to a mandatory-admission lower bound as if the two contracts were the same.

## Fit the prior on an independent probe

Rank experts by the number of blocks that touch them, counting at most once per block and layer. Retain the top $C$ with lower expert ID breaking ties. This minimizes cold requests on the fitted fixed routes. It cannot by itself establish performance after deployment. A short prologue can be particularly noisy when only a few blocks have been observed.

[Screened transfer](../luckyroute/tie_transfer.py) first compares the source ranking against the local optimum and the expected coverage of a random roster. The source must recover more than half the local excess over random selection. After a pass, hold out each local chunk in turn and select a source weight that minimizes cold requests summed over those folds. A failed screen uses the local ranking. The [projection rule and formulas](RSI_ARCHITECTURE_SPEC.md) specify how the result becomes an immutable trial.

The CPU stress test uses the DeepSeek-V4.1 allocation of 7,040 slots across 40 layers, with six selected experts out of 384. Source and local identities must align. We perturb the source by rotating expert IDs by 192 in an increasing fraction of its first 32 chunks. We also test a historical prior and variable-width counts from GSM8K training questions. The nine rotations and two other sources, each with probes of 128, 512 and 2,048 positions, give 33 **related cases**. Each case scores the same last 6,144 positions, even when the probe is shorter. The rotations simulate corrupt priors and do not alter the actual model or record hardware traffic.

The third text schedule informed the design. Only the fourth was reserved for confirmation. The coverage threshold, candidate weights, scoring suffix and perturbation grid were fixed before capturing it.

### Fixed native routes

The [comparison](../benchmarks/results/transfer_stress.json) counts cases with fewer, equal or more cold requests than the local mask. Raw pooling adds unnormalized counts. Screened pooling does the same only after a pass. Weight selection normalizes each source before fitting. The last column reports the worst change across the 33 cases, relative to local.

| Schedule | Method | Fewer | Equal | More | Worst change |
|---|---|---:|---:|---:|---:|
| Design | Source alone | 6 | 0 | 27 | +238.16% |
| Design | Raw pooling | 8 | 0 | 25 | +139.89% |
| Design | Screened pooling | 8 | 15 | 10 | +34.79% |
| Design | Screen and select weight | 10 | 23 | 0 | 0.00% |
| Confirmation | Source alone | 7 | 0 | 26 | +261.54% |
| Confirmation | Raw pooling | 10 | 0 | 23 | +132.13% |
| Confirmation | Screened pooling | 10 | 15 | 8 | +36.51% |
| Confirmation | Screen and select weight | 9 | 24 | 0 | 0.00% |

The second stage matters even after screening. With half the source chunks corrupted and 512 local positions, the source passes. Pooling raises the count from 161,420 to 182,363. Weight selection chooses zero and reproduces the local mask. With only 128 local positions the same partially corrupted source helps at weight 0.5, reducing the count from 198,786 to 178,898. Both unrelated sources fail screening at all three probe lengths.

The procedure also loses opportunities. With the unperturbed source and 512 local positions, raw pooling achieves 116,168 requests and the chosen weight gives 130,402. The absence of regressions against local on one confirmation suffix is not a safety guarantee. Distribution changes after the probe remain invisible to this screen.

### Transfer under full teacher forcing

On the last twelve 512-target spans of the confirmation schedule we hold the **parallel** routing algorithm and its 0.235078 mixture ceiling fixed and substitute different logical rosters. The [full forwards](../benchmarks/results/transfer_quality_summary.json) use DeepSeek-V4.1 on an Apple M2 Ultra. All 480 native gate checks pass and the unmodified targets, cold counts and losses agree with the separate probe run. The first row uses unmodified routing with the historical roster for counting. The other rows apply the mixture ceiling. Reported perplexity (PPL), full-vocabulary KL from the original model in nats per token and top-one agreement measure the model. Requests count simulated cold IDs per block on the changed routes.

| Roster | Simulated requests | PPL | KL | Top-one agreement (%) |
|---|---:|---:|---:|---:|
| Original | 439,116 | 4.4351 | 0.0000 | 100.00 |
| Historical | 273,461 | 4.6405 | 0.0905 | 88.90 |
| Source only | 34,065 | 4.5126 | 0.0801 | 90.36 |
| Local 128 | 76,540 | 4.5485 | 0.0909 | 89.83 |
| Selected 128 | 32,934 | 4.4816 | 0.0692 | 90.67 |
| Local 512 | 58,383 | 4.5352 | 0.0835 | 89.47 |
| Selected 512 | 40,368 | 4.5209 | 0.0784 | 89.91 |
| Local 2,048 | 36,761 | 4.5248 | 0.0780 | 90.14 |
| Selected 2,048 | 30,826 | 4.4919 | 0.0735 | 90.90 |
| Raw 50% corruption | 66,969 | 4.5104 | 0.0824 | 89.50 |
| Arithmetic counts by block | 180,666 | 4.6462 | 0.0959 | 88.46 |
| Arithmetic counts by position | 179,177 | 4.6245 | 0.0950 | 88.57 |

The source is a different passage schedule from the same corpus and model. The selected source weights for 128, 512 and 2,048 local positions are 15/16, 1/4 and 1/4. Compared with fitting locally, these choices reduce requests by 56.97%, 30.86% and 16.14%. Relative PPL changes are −1.47% [−2.90, +0.17], −0.31% [−1.81, +1.04] and −0.73% [−1.93, +0.39]. These are descriptive paired 95% intervals resampling whole spans 10,000 times, without multiplicity correction. None establishes better quality. More probe data does not always help the selected policy. At 512 positions it costs 18.50% more requests than trusting the clean source alone.

With half of the source chunks corrupted, raw pooling at 512 local positions raises requests by 14.71%. The selected weight of zero returns exactly the local roster. That alias shares its measured forward and contributes no additional sample. The arithmetic masks illustrate a second failure mode. The block-count mask requests over five times as many cold experts as the clean same-corpus prior. It also costs 0.83% more requests than the arithmetic token-count mask on these new inputs. The local optimum on fixed training routes does not order the costs of changed full-model inputs.

All proposed rosters round-trip through the controller and the profile parser. No proposal has the required paired local serving measurements, so none was staged. The relative sizes of these simulated unions need not survive mandatory cache admission.

## Which experts should survive a substitution?

The [subset selector](../luckyroute/subset_guard.py) holds the original residents and any original cold experts already requested in the current prefix. Consider dropping $d$ more original cold experts and replacing them with the $d$ highest-ranked unused residents. The replacement mass $B$ is fixed at this count. If the retained native mass is $A$ and original mass $G>0$, the overlap between the normalized mixtures is

$$
1-\operatorname{TV}=\frac{A}{\max(G,A+B)}.
$$

Both $A/G$ and $A/(A+B)$ are nondecreasing in $A$ where defined. Dropping the $d$ smallest uncommitted gate weights therefore minimizes TV at that count. Pick the largest feasible $d$. After the original and resident shortlists are known, this takes one sort of $k$ weights and a prefix scan. Zero total native mass falls back to the original choice.

The more expensive reference enumerates all subsets for $k\le6$. Among equal feasible counts it can prefer earlier ranks or maximize the sum of earlier native appearances of retained experts in the block. A cheaper variant tries one additional order, dropping the least frequent experts first with lower weight as a secondary criterion. It accepts this order only when it achieves the same count as sorting by weight. Both methods use only earlier occurrences. Neither optimizes the union across future positions.

### CPU comparison on four traces

All [counts](../benchmarks/results/subset_priority.json) are distinct cold requests at width eight and a TV ceiling of 0.235078. Each trace contains 40,960 layer-blocks. Inputs and the historical roster are fixed.

| Trace | Enumerate by rank | Enumerate by frequency | Sort by mass | Try frequency first | Offline minimum with ranked refill |
|---|---:|---:|---:|---:|---:|
| Development | 319,711 | 317,192 | 320,867 | 317,797 | 295,386 |
| Second | 316,202 | 313,902 | 317,021 | 314,195 | 292,287 |
| Third | 324,647 | 322,109 | 325,816 | 322,703 | 299,986 |
| Confirmation | 327,967 | 325,543 | 328,905 | 326,011 | 302,846 |

Frequency reduces requests by 0.74% against rank on the last trace. The two-sort approximation uses 468 additional requests relative to the frequency enumeration. A downstream effect of that size is hard to infer from counts. A policy can change assignments in many rows even when aggregate counts are nearly identical.

### Which savings survive changed hidden states?

These policies use the same 6,144 confirmation targets as the roster study, with the historical mask fixed. The [measured outputs](../benchmarks/results/transfer_quality_summary.json) come from separate teacher-forced forwards. The request column is simulated. The common parallel reference is repeated for comparison.

| Selection | Simulated requests | PPL | KL | Top-one agreement (%) |
|---|---:|---:|---:|---:|
| Parallel | 273,461 | 4.6405 | 0.0905 | 88.90 |
| Sequential by key | 248,515 | 4.7140 | 0.1078 | 87.78 |
| Enumerate by rank | 247,471 | 4.6969 | 0.1056 | 87.68 |
| Enumerate by frequency | 246,342 | 4.7692 | 0.1094 | 87.04 |
| Sort by mass | 248,810 | 4.6923 | 0.1024 | 88.05 |
| Try frequency first | 246,274 | 4.7036 | 0.1093 | 87.43 |

Crediting earlier purchases before the current decision reduces the parallel count by 9.12% and increases PPL by 1.58% [0.06, 3.21]. Within the enumerated subsets, frequency saves 0.46% against rank and increases PPL by 1.54% [0.01, 3.18]. The two-sort rule and frequency enumeration have almost equal request counts on their respective forwards. The former changes PPL by −1.38% [−2.85, +0.14] against the latter. The fixed-input comparison has a different order. This is possible because each policy changes the inputs to subsequent layers.

### Choose substitutes from earlier requests

A uniform penalty makes two rules easy to confuse. Let $X$ be the native top $k$, $A$ the penalized proposal, and $P$ the residents and all proposals through the current position in a fixed block. The two rules share every eligible native expert $C=X\cap P$.

- **Restricted** chooses the best $k$ in $A\cup C$. It keeps the best resident substitutes for native experts that remain unavailable.
- **All eligible** chooses the best $k$ in $P$. A nonnative expert requested at an earlier position can replace a resident even if it lost to the native top $k$ at the current position.

For example, take $k=1$, one resident with key 1, a new cold expert with key 3 and a previously requested cold expert with key 2. Subtract 3 from cold keys. The proposal selects the resident. Restricted keeps it. All eligible selects the expert with key 2. Lower that key to zero and the two policies agree without changing the native list or proposal. This is why equality of the two ordered lists suffices to prove grouping invariance for the restricted rule. The general rule also depends on the ordering of eligible alternatives. Both require the same initial history.

[Exchange](../luckyroute/filler_exchange.py) uses the extra candidates only when their inclusion preserves the local TV bound of Restricted. Write $m=k-|C|$. For each possible $j$ from zero through $m$, add to $C$ the $m-j$ highest-key nonnative residents and the $j$ highest-key nonnative eligible cold experts. Skip a prefix longer than the corresponding list. With $G$ the sum of unmodified mixing scores and $S$ the candidate set, the gate TV is

$$1-\frac{G(C)}{\max(G(X),G(S))}.$$

The numerator stays constant. In particular, when $C$ is empty all distances are one. Check every prefix count because key order may differ from mixing-score order. Among candidates at most as far as $j=0$, maximize key sum and break ties toward smaller $j$. In exact arithmetic $j=0$ reproduces Restricted. Unconstrained maximization attains the key sum of All eligible. The optimality claim is limited to these ordered prefix pairs.

Every proposed cold expert is native under the common penalty. Every additional cold expert in $S$ already appears in the prefix. The three rules therefore give identical cold unions for every prefix at fixed inputs. Reductions on the device can differ in their last bits. The implementation checks the two comparisons again in final key order and falls back to Restricted if necessary.

The [cross-domain experiment](../artifacts/substitute_plan.json) separates comparisons at the same gate inputs from effects on later layers. It uses independent model forwards on groups of mathematics questions with solutions and programming prompts with reference code. It measures text prediction on the concatenated tokens, without grading answers. The logical resident list and simulated unit costs are fixed. The two planned contrasts compare Restricted with the order-controlled uniform proposal. Comparisons involving All eligible and Exchange are exploratory.

| Text corpus | Selection | PPL | KL | TV | Top-one agreement (%) | Simulated requests |
|---|---:|---:|---:|---:|---:|---:|
| Math | Original | 2.1370 | 0.0000 | 0.0000 | 100.00 | 680,779 |
| Math | Proposal | 2.3392 | 0.1343 | 0.2434 | 90.00 | 277,268 |
| Math | Restricted | 2.2837 | 0.1044 | 0.1868 | 91.29 | 276,232 |
| Math | All eligible | 2.2765 | 0.1026 | 0.1867 | 91.50 | 276,279 |
| Math | Exchange | 2.2804 | 0.1037 | 0.1866 | 91.50 | 276,088 |
| Code | Original | 2.2619 | 0.0000 | 0.0000 | 100.00 | 415,531 |
| Code | Proposal | 2.3537 | 0.0840 | 0.1363 | 93.30 | 109,443 |
| Code | Restricted | 2.3187 | 0.0685 | 0.1175 | 93.77 | 109,331 |
| Code | All eligible | 2.3194 | 0.0686 | 0.1174 | 93.75 | 109,242 |
| Code | Exchange | 2.3168 | 0.0685 | 0.1174 | 93.99 | 109,416 |


On a single M2 Ultra GPU with simulated residency and separate teacher-forced forwards on oMLX 0.8.9 (including Original and Proposal controls over 24 groups of 512 prediction targets drawn from the first 513 tokens of each group), planned within-corpus PPL changes for Restricted versus Proposal are -2.37% (95% CI [-3.73, -0.86]%) on MATH-500 and -1.49% (95% CI [-2.22, -0.74]%) on MBPP+. Restricted remains above Original by +6.86% on MATH-500 and +2.51% on MBPP+, and this text-prediction evaluation does not grade tasks.

At 491,520 fixed layer positions per corpus, All eligible raises gate total variation over Restricted on 1,493 rows in math and 342 rows in code, whereas Exchange produces 0 increases on either corpus.

In separate model forwards, exploratory Exchange versus Restricted PPL intervals span zero on both MATH-500 (-0.15%, 95% CI [-0.95, 0.54]%) and MBPP+ (-0.08%, 95% CI [-0.50, 0.36]%).

### Calibrate reuse before admission

Allowing a larger change in the mixture can **increase** the number of requests. Consider two experts per position. On the first row cold expert $x$ has score 0.6 alongside a resident at 0.4. A second resident has score zero. At every later row $x$ ties a different cold expert at 0.5, with the new one first. Both residents have zero score there. Set keys equal to scores.

At a ceiling of 0.5, the first row buys $x$. This one credit suffices for all later rows. At 0.65 the first row skips $x$. Every later row then buys its own first choice. The cost rises from one to $b-1$ even though no individual position has a tighter constraint. The [supplement](paper/luckyroute_supplement.pdf) proves this multiplier is tight for aligned orders and gives a tight additive bound of $(b-1)(k-1)$ extra requests for arbitrary biases.

The [CPU calibration code](../luckyroute/paid_curve.py) starts each block with one interval $[0,1)$ and no purchases. For every current interval let $u_j$ be the required TV when the rule credits earlier purchases and adds the first $j$ native cold IDs. The first accepted length is $j$ on the intersection of the interval with $[u_j,\min_{i<j}u_i)$. Split on these endpoints and advance each piece with its own updated paid set. There are at most $1+\sum_t(2^{c_t}-1)$ pieces per block in exact arithmetic, where $c_t$ counts original cold IDs on row $t$. The code uses the actual float32 or float64 tests, including the parallel fallback. Combining blocks or layers adds **signed** jumps at common thresholds. The closest match is a scan over the attainable counts.

```python
from luckyroute.paid_curve import combine, partition

# Each tuple contains fixed keys, nonnegative mixing scores and a resident mask.
layers = [partition(keys, scores, hot, k=6, width=8).total()
          for keys, scores, hot in layer_inputs]
curve = combine(layers)
ceiling, achieved = curve.closest(target_requests)
```

[Replay on fixed inputs](../benchmarks/results/paid_curve.json) finds an increase somewhere in 14,739 of the 40,960 blocks of eight. The same blocks reverse when recomputing distances with float64 sums. Many changes cancel when aggregating the costs. Of 577,293 changes in the total, 18,559 are positive and the largest rise above a preceding minimum is six requests. The practical gain from an exact match is small here.

| CPU inputs | Parallel target | Original grid choice | Exact calibration choice |
|---|---:|---:|---:|
| First 2,048 positions | 85,644 | 85,627 | 85,644 |
| Next 6,144 positions | 268,057 | 267,763 | 267,812 |
| First 64 positions on each of 16 separate passages | 42,355 | 42,298 | 42,308 |

Both ceilings were fitted on the first row of the table. The original grid uses 0.197. The first exact match is 0.19693642854690552. Exact calibration still leaves a gap of 245 requests on the next 6,144 positions. The earlier model evaluations used the grid value. No new perplexity or latency follows from this audit.

## Commit decisions by sequence position

[Prefetch-Steered Routing](https://arxiv.org/pdf/2610.34721#page=18) separates logical membership from asynchronous readiness and discusses per-position rollback. There is another source of variation in a block verifier. Even a deterministic block pool can contain requests made only by positions that will be rejected.

[PrefixHistory](../luckyroute/prefix_history.py) maintains one history per sequence and layer. Number committed input positions from zero. A logical epoch consists of the next eight consecutive positions on this timeline. A forward invocation may start or end inside an epoch. The logical epoch boundary does not move when the draft length changes.

Let $p_e$ count blocks touching expert $e$ in the placement probe. At the start of epoch $b$, rank experts by

$$
p_e + g\sum_{u=\max(0,b-W)}^{b-1}\mathbf1\{e\in\bigcup_{t\in u}X_t\}.
$$

Here $W$ is the number of preceding epochs retained and $g$ the weight assigned to each recent touch. Both are integers. The history uses unpenalized choices at the current layer's actual inputs. Counting only the router's chosen substitutes could reinforce an earlier mistake. Previous layers can change later layers' inputs, so native votes may differ between policies even on identical text.

Within an epoch the roster is fixed. Each position first selects the smallest ranked cold prefix satisfying the local mixture limit. It can then restore an original expert that a previous position has already requested in the epoch. A new epoch clears this credit. Logical credit can cross an invocation boundary and may require a fresh physical load.

```python
from luckyroute.prefix_history import PrefixHistory, Schedule

state = PrefixHistory(prior_counts, Schedule(capacity=176, k=6, tau=0.23, gain=1))
trial = state.preview(keys, mixing_scores)
selected = trial.ids
state.commit(trial, accepted)
```

The snippet illustrates the single-layer CPU interface. Supply the actual per-layer capacity, gate inputs and number of **accepted input rows**, including any committed anchor. Calling `commit(trial, 0)` discards the whole trial. A new preview invalidates the old one. Recompute a corrected token with its own inputs. The scheduler must use the same committed length on every layer. The prototype owns neither the KV cache nor the draft model.

**Why partitioning no longer matters for a fixed stream of gate inputs.** Two executions with the same committed prefix have exactly the same completed epochs and at most seven saved partial rows per layer. Their integer vote totals and ordered roster therefore agree. Within the next epoch, each decision only depends on that roster and the rows through the current position. Replaying the partial rows reconstructs their credits. Induction on committed positions gives the same IDs after any partition and any rejected suffix, assuming deterministic row arithmetic and tie order. The reference tests vary draft lengths, rejected suffixes, ties and widths from one to sixteen. The property says nothing about arithmetic drift across backends or about equality to the unmodified model.

For a full span, exclusive prefix sums give all history counts in parallel. A permutation puts the eligible experts in a common column prefix for the [mixture selector](../luckyroute/mass_guard.py). Strict ranks preserve the original order under the permutation. The router normalizes the original mixing scores. The CPU streaming form stores $O((W+w)E)$ values per layer for width $w$. The vectorized span implementation uses temporary arrays proportional to sequence length and is intended for experiments.

### Publish one accepted length across all layers

[CommittedSequence](../luckyroute/committed_routing.py) implements a bounded CPU version of the same rule. Bind a separate instance to each sequence and keep its configuration fixed. A call accepts between one and sixteen input positions. Submit layers in model order, then commit the accepted **input** length once. A sampled correction whose gate inputs have never run must be evaluated in the next call. An exception or an incomplete call inside the context manager discards the staged decisions. The operation builds the replacement state for every layer before publishing it.

```python
from luckyroute.committed_routing import CommittedSequence

sequence = CommittedSequence(probe_counts, schedules)
with sequence.begin(proposed_positions) as step:
    for layer, (keys, scores) in enumerate(gate_rows):
        route = step.route(layer, keys, scores)
        # The caller dispatches route.ids with the original mixing scores.
    step.commit(accepted_input_positions)
```

A partial epoch keeps the union of earlier native IDs and the union of earlier selected cold IDs. The second union reconstructs the credits for the next segment. Adding a set of eligible experts to an existing top-$k$ requires reconsidering only the old winners and the added IDs, given the same strict ordering. Every original cold expert selected on its first use survives restricted recovery. Thus later calls need no stored raw scores to reproduce that prefix. At an epoch boundary, add the native set to the sliding counts and remove the expired set. The ring stores a packed bit per expert per completed epoch. If a single speculative call spans a boundary, the router computes provisional masks for later rows using the earlier rows of that call. A rejected suffix never enters the committed ring.

The [replay](../benchmarks/results/committed_replay.json) takes one 512-position passage from the development trace after the probe. Its mask history uses gain four and the original TV ceiling. We preserve the top six native and resident entries at each layer and position, check the resulting ordered IDs against the full capture's digest, and compare native votes, eligibility and selected demand to the independent block archive. The stress test uses real gate inputs on the committed path and artificial keys for the discarded suffix. It is an invariance test on fixed inputs, with no measurement of MTP acceptance.

| Partition | Calls | Accepted positions | Discarded | Fully cancelled calls | Earlier rows per layer that need no replay |
|---|---:|---:|---:|---:|---:|
| Sixteen at a time | 32 | 512 | 0 | 0 | 0 |
| One at a time | 512 | 512 | 0 | 0 | 1,792 |
| Varying length with interruptions | 118 | 512 | 499 | 17 | 412 |

All three partitions match the reference at every one of the 20,480 layer-positions. For 40 layers of 384 experts, the peak committed array payload is 199,680 bytes. The largest pending ID payload is 15,360 bytes, two sets of six 16-bit IDs for each of 16 rows in 40 layers. These counts exclude Python objects, working arrays, outputs, KV state and expert weights. They establish no latency or device-memory saving. The caller remains responsible for committing the KV prefix consistently.

### What survives pruning a tree?

With topological parent array `[-1, 0, 0, 1]`, node 3 may use its own, node 1's, and node 0's first-pass choices and resident experts, never those requested only by node 2. Parent index `-1` denotes root, with a maximum of 16 nodes. An optional `parent_indices` parameter in [NumPy](../luckyroute/_burst_router_numpy.py) and [Metal](../luckyroute/_burst_router_metal.py) supports this mode. Omitting `parent_indices` selects global sharing, so pruning can change outputs. With fixed inputs and path multipliers, parent mode protects against sibling deletion.

An eligibility mask remains necessary even in global mode. Consider two identical rows with `k=2`, selection keys `(10, 9, 7)`, cold penalties `(10, 10, 0)`, no resident experts, and rank multipliers `(1, 0)`. The first pass produces `(2, 0)`, and merely waiving selected IDs' penalties for the second pass yields `(0, 1)`, introducing an unpaid cold ID 1. Strict eligibility yields `(0, 2)`.

A separate [committed reference](../luckyroute/committed_routing.py) for the mixture ceiling groups nodes by their last ancestor ending an epoch. For each node, a chain through only its ancestors inherits the exact same partial payments and native votes. At an epoch boundary the same votes yield the same roster. Induction on depth therefore gives the same result as running that chain alone.

```python
with seq.begin_tree(parents) as step:
    for layer, (keys, scores) in enumerate(gate_rows):
        ids, mask = step.route(layer, keys, scores)
    if accepted_node is None:
        step.abort()
    else:
        step.commit_to(accepted_node)
```

A [replay](../scripts/replay_tree_history.py) of 16-node synthetic trees used archived shortlists at accepted positions and random gates elsewhere. Across 179 calls, 26 were cancelled. The verifier discarded 2,352 rows, and 45 accepted paths crossed an epoch boundary. [Ordered IDs and resident masks](../benchmarks/results/tree_history.json) matched the reference across all 512 accepted positions and 40 layers (20,480 checks). The caller must synchronize KV updates with the committed path. This replay measures neither draft acceptance nor transfer time.

### Crossing verifier calls with a fixed mask

We can test the boundary rule without a moving eligibility mask. In this experiment a group starts at each multiple of eight committed verifier inputs within a request. The count starts at the first verifier anchor. An anchor is the already chosen input preceding the current drafts. When the verifier accepts $m$ drafts, commit the anchor and those $m$ input rows. A correction that has not run through the model belongs to a later call. A response cap can truncate the emission queue after a verification step, so this committed length need not equal the number of output tokens.

The [Metal kernel and sequence state](../luckyroute/epoch_metal.py) support a single stream and calls of at most eight positions. No past keys are recomputed. The partial group stores the selected expert IDs of earlier retained inputs. For the uniform and parallel TV rules, every cold proposal belongs to the row's original top $k$ and survives recovery, in exact arithmetic with stable tie resolution. Every extra recovered cold ID originated in an earlier proposal. Consequently, for each layer and partial group, the union of selected cold IDs equals the union of proposed cold IDs. The short history reconstructs eligibility as long as the mask and the rule stay fixed. This property does not apply to an arbitrary first pass.

A call can straddle one boundary. A threadgroup uses two disjoint arrays of first-request indices and seeds the first from the prior selections. Current requests update the array for their own group. A barrier separates these writes from the recovery reads. At 384 experts these two arrays take 3,072 bytes per threadgroup. A full partial-group history for 40 layers takes at most $40\cdot7\cdot6\cdot4=6{,}720$ bytes of uint32 payload. Views can keep larger backing buffers alive. These counts exclude KV state and physical transfers.

The [isolated adapter](../scripts/capture_epochs.py) runs DeepSeek-V4.1 on the same prompt suite as the paper. Each of four configurations gets a fresh server. They use a uniform penalty of 0.41 and the same block-frequency roster from the independent arithmetic training probe. One policy resets credit on every invocation, the other carries it across invocations by committed position. Each runs with the ordinary draft schedule and with at most one draft per call. Clipping uses the server's proposal-prefix operation before verification. The observer rejects overlapping requests, skipped layers, unexpected verifier shapes and a mismatch between the accepted input count and the first cache layer's position increment. It publishes a single successor snapshot only after the verifier returns successfully. Neither the observer nor the local adapter is installed in the persistent server.

The [independent audit](../scripts/audit_epochs.py) uses the original and penalized shortlists to recompute both policies. It checks every decision, including discarded rows, then concatenates only retained inputs, repartitions the stream into groups of eight and checks again. The per-invocation count charges any expert absent from the fixed roster once per layer and call, including rejected work. Carrying credit across calls can increase this count. The earlier purchase may have been evicted. A shared group of eight and a hardware submission are different accounting intervals.

### What changes under a different draft schedule?

The [device tests](../benchmarks/results/epoch_metal.json) exercise both the uniform and parallel TV rules in 2,816 cases covering 12,672 positions. The ordered IDs match NumPy, and the weights match whole-group Metal evaluation bit for bit. This includes noncontiguous inputs and calls crossing a group boundary. These tests hold the gate inputs fixed.

Next we vary the schedule while the real verifier generates text. Reset uses only the current invocation. Carry uses committed groups of eight. Usual allows up to seven drafts per call, Short at most one. The [instrumented runs](../benchmarks/results/epochs_summary.json) exclude a warm-up for each server. Each row below covers the same eight prompts. Inputs include rejected work. A rejection discards at least one input.

| Server | Calls | Inputs | Retained | Rejections | Discarded | Checked layer rows |
|---|---:|---:|---:|---:|---:|---:|
| Reset, usual | 631 | 2,048 | 1,728 | 232 | 320 | 81,920 |
| Carry, usual | 666 | 2,132 | 1,728 | 263 | 404 | 85,280 |
| Reset, short | 946 | 1,892 | 1,728 | 164 | 164 | 75,680 |
| Carry, short | 980 | 1,960 | 1,728 | 232 | 232 | 78,400 |

Compare runs only through the last common retained input for each prompt. Equal counts matching response fingerprints out of eight. The next columns count common inputs, their layer rows and rows where ordered IDs differ. Matched requires that the native and proposal lists have agreed for that layer from the start of the current committed group through this position. The last column restricts changed decisions to matched histories.

| Comparison | Equal | Inputs | Rows | Native | Proposals | Decisions | Matched | Changed if matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reset, usual vs Reset, short | 0 | 269 | 10,760 | 4,695 | 4,494 | 4,741 | 3,744 | 86 |
| Carry, usual vs Carry, short | 8 | 1,728 | 69,120 | 0 | 0 | 0 | 69,120 | 0 |
| Reset, usual vs Carry, usual | 0 | 477 | 19,080 | 9,551 | 9,274 | 10,091 | 4,840 | 158 |
| Reset, short vs Carry, short | 0 | 327 | 13,080 | 6,534 | 6,356 | 6,797 | 3,736 | 93 |

**CPU replay of captured lists.** Each line uses one run's gate inputs and holds them fixed. The first three counts are substitutions relative to native selections, measured only on retained inputs. The next two count layer rows with different decisions under Reset and Carry. Before a boundary, Carry can reuse an older purchase. After a boundary in the same call, it can lose eligibility that Reset would preserve. The last two columns count cold requests per invocation under a fixed mask, including unretained inputs.

| Input trace | First pass | Reset | Carry | Changes before | Changes after | Reset requests | Carry requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reset, usual | 91,130 | 82,472 | 75,840 | 7,340 | 1,513 | 45,731 | 51,020 |
| Carry, usual | 90,276 | 82,416 | 75,115 | 7,742 | 1,357 | 46,453 | 52,225 |
| Reset, short | 92,671 | 88,789 | 77,081 | 10,606 | 483 | 50,840 | 59,988 |
| Carry, short | 90,276 | 86,730 | 75,115 | 10,458 | 421 | 50,618 | 59,818 |

The two Carry runs execute 666 and 980 verification calls, respectively. They agree on all 1,728 retained inputs and all 69,120 final layer decisions. The proposals agree too. With Reset, the runs share only 269 input positions across prompts and none of the eight response fingerprints. Even among 3,744 layer rows with matching native and proposal histories since the last multiple of eight, 86 make different decisions. The Reset calls see different starting points within those histories.

This is evidence on eight capped, greedy responses. Matching current inputs alone would not imply identical proposals under other batching shapes, floating-point reductions or mutable masks. The fixed-input argument applies when the relevant proposals, original experts, their ordering and the reset position agree. The counterfactual replay under Carry reduces substitutions on all four trajectories. At the same time the recorded counts per invocation rise by 5,289 to 9,200. Whether these extra requests incur actual loads depends on what survives in memory.

#### Can better call boundaries eliminate the differences?

The two runs with committed groups supply the same lists. This lets us [move only the boundaries](../scripts/audit_partition_effects.py) without changing the hidden states or feeding decisions back into the model. For each invocation, keep only the anchor and accepted inputs. Prefix visibility ensures that removing the rejected suffix preserves the retained decisions within that invocation. In [CPU replay](../benchmarks/results/partition_effects.json), applying Reset at the two observed schedules changes 4,919 of 69,120 layer decisions. In total 5,540 IDs change across 720 of the 1,728 positions.

A simple test reveals many boundaries. Suppose a layer omits a native expert from its current proposal but proposed it one row earlier. A cut immediately before this row makes the expert unavailable. Without a cut it is available. Under the uniform penalty this suffices to change the recovered list. At least one layer gives such a witness at 1,510 of the 1,720 gaps. The two schedules disagree on 555 cuts. Counting only these adjacent witnesses already explains 2,621 of the differing rows.

For an exact bound, allow **both** schedules to choose cuts in hindsight. Keep their call counts for each prompt and impose positive retained lengths of at most eight and two. A sequence of retained lengths need not be achievable by model acceptance. The relaxation gives the optimizer more freedom. Let $m_{t\ell}(a)$ count native IDs proposed within the last $a+1$ positions, including the current row. Here $a$ is the number of retained predecessors since the last cut. These sets are nested in $a$. The nonnative fillers come from a fixed ordered list. Therefore changing the age from $a$ to $b$ replaces exactly $|m_{t\ell}(a)-m_{t\ell}(b)|$ IDs at that row and layer.

The [dynamic program](../luckyroute/partition_effects.py) keeps both ages and both numbers of calls. The first position starts the first call on each side. At every next position consider all four reset and continue combinations within the limits. For each new state add one per layer with unequal counts. Every pair of legal partitions has one path. Since all future costs depend only on that state and the fixed lists, retaining the best value per state yields the exact optimum. Summed over prompts, the **minimum is 902 differences**, and the maximum is 12,424. Each prompt contributes a positive minimum, from six to 458 differences.

A single-schedule version assigns additive costs to each feasible segment. It also counts the partitions and their total costs using exact integers. The table compares each schedule with committed groups of eight on the same inputs. Each interval optimizes one column independently. The observed boundary columns use the retained lengths of the corresponding run.

| Draft limit | Calls | Observed differences | Attainable differences | Observed cold requests | Attainable cold requests |
|---|---:|---:|---:|---:|---:|
| Seven | 666 | 9,099 | 2,030–13,569 | 39,355 | 31,868–43,989 |
| One | 980 | 10,879 | 9,305–12,572 | 46,013 | 44,205–47,852 |

Charge a cold proposal only on its first occurrence in a segment. Even the cheapest short schedule needs 216 more of these requests than the most expensive usual schedule. The table excludes all rejected work. It neither estimates physical loads nor accounts for effects on acceptance.

### Test stability at natural stopping points

The [lightweight binding](../luckyroute/epoch_runtime.py) keeps the layer lists on the device. It is opt-in and process-local. It binds only a dedicated worker running one immediate, greedy verifier chain. Every call checks the request, layer order, shape, acceptance counters and first cache layer's position increment before publishing a new snapshot. A failed cycle cannot be resumed from the old state. A new request starts empty. Two bytes per call encode the original proposal width and copy flag, the verified width, and the retained length. The binding keeps per-layer expert selections on the device.

**Long proposals.** A context match can propose more tokens than the usual draft head. In a separate replacement trial we saw 15 copied tokens plus the anchor reach a kernel built for eight positions. A shape check stopped the worker. The adapter now calls the engine's own prefix clipping routine before verification. This trims the draft distributions together with the candidate tokens. Both routing rules use the same limit of seven drafts in the usual schedule and one in the short schedule. We repeated the affected comparisons with the same question lists and orders. The interval and physical replacement evaluations use verified widths, including the anchor.

The [fixed evaluation plan](../artifacts/partition_plan.json) reserves 40 GSM8K test questions outside the first two timed arithmetic studies. It compares the same four schedule and grouping combinations. We compare the digests of both streamed and visible text, generated lengths and termination reasons. A matching fingerprint is a weaker observation than equality of the internal state. We keep capped responses in the primary denominator. This is a reproducibility check with fixed server order, separate from the task-rate studies.

**[Live comparison](../benchmarks/results/partition_summary.json) on DeepSeek-V4.1.** Changing the draft limit preserves 14 of 40 output fingerprints under Reset and all 40 under Carry. The difference is 65 percentage points. Twenty-six questions move to agreement and none move away. A conservative paired 95% interval is 35.7 to 81.0 points using Bonferroni-adjusted Clopper–Pearson limits on the two discordance rates. The exact two-sided McNemar test gives $p=2.98\times10^{-8}$. These calculations treat questions as independent. Fixed server order and cache history within each arm may introduce dependence.

| Rule | Drafts | Calls | More than one draft | Inputs verified | Inputs retained | Generated tokens | Correct | At cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reset | Usual | 1,682 | 1,081 | 6,789 | 5,530 | 5,530 | 40 | 0 |
| Reset | Short | 3,032 | 0 | 6,064 | 5,592 | 5,594 | 38 | 2 |
| Carry | Usual | 1,730 | 1,107 | 6,913 | 5,626 | 5,628 | 38 | 2 |
| Carry | Short | 3,054 | 0 | 6,108 | 5,626 | 5,628 | 38 | 2 |

Each rule has 38 pairs with two natural stops. Reset preserves the visible text on 24 of its 38 and the full fingerprint on 14. Carry preserves both on 38. The parsed number agrees on all 38 under each rule. The two truncated pairs under Carry have matching fingerprints too. A stable output need not be a correct answer. The binding measures one greedy stream with a fixed roster and no batching across requests.

**Service counters on matched responses.** Under Carry both schedules produce 5,628 output tokens at the same limits. Reducing the maximum draft length from seven to one increases the call count by 76.53%, from 1,730 to 3,054. Discarded verifier inputs fall from 1,287 to 482. The loader reports 1,335,339 and 1,480,910 expert lookups, respectively. Misses fall from 90,555 to 88,994. Misses fall on 33 questions and rise on seven. Removing any one pair of recorded counts leaves a reduction between 1,425 and 1,625. This exploratory calculation does not change the preceding cache history. The totals include prefill. They establish neither an SSD traffic reduction nor a latency effect.

We repeated all 160 requests after instrumenting the raw proposal widths. None of the 9,498 verification calls exceeded eight inputs before clipping. Stream digests, visible digests, output lengths, cycle partitions, hit and miss counts, and answer verdicts all matched the earlier isolated run. This checks repeatability on the same inputs. We count each question once.

### Retain previous purchases at fixed capacity

Counting a request each time it appears in a new call assumes no physical retention of an earlier cold purchase. We can give a stronger guarantee in a specific cache model. Consider a single layer with $C$ equal-size slots. All IDs required by one call must fit simultaneously. There is no intervening traffic, prefetch, or bypass, and a miss loads one expert. The [policy](../luckyroute/epoch_cache.py) maintains two sets of IDs. Only one set occupies weight memory.

Let $F_t$ be the union proposed in call $t$, including positions that will be rejected. Let $P_t$ contain cold proposals from the current epoch's earlier **retained** positions. At most $w-1$ such positions exist. With up to $w$ positions per invocation, $C\ge(2w-1)k$ suffices to hold $F_t\cup P_t$. For our parameters this is 90 slots. The actual sufficient condition per call is $C\ge|F_t\cup P_t|$. The bound on the final demand $D_t\subseteq F_t\cup P_t$ follows from the recovery rule. Reused IDs after a boundary inside a call come from that call itself.

1. Simulate first-pass replacement in a **virtual cache** $S_t$. Protect $P_t$, admit $F_t$ and evict only outside their union. The simulation uses IDs and policy metadata.
2. Update the **physical cache** $R_t$ to serve $D_t$. Keep every item of $R_{t-1}\cap S_t$. Evict in least-recently-used order among the remaining items only as needed. Since $D_t\subseteq S_t$ and both caches have size $C$, enough slots exist. Unused slots can retain additional weights.
3. Advance the logical pins after the acceptance decision. Every newly pinned proposal has been used in both plans because a first-pass cold ID survives recovery. Every older surviving pin was protected throughout. This proves inductively that $P_t$ starts each call resident in both caches. Loads incurred on rejected work stay charged even when their pins disappear.

Write $a_t=|F_t\setminus S_{t-1}|$ and $b_t=|D_t\setminus R_{t-1}|$. The number of virtual entries missing on the physical device, $\Phi_t=|S_t\setminus R_t|$, satisfies

$$
\Phi_t = |S_t\setminus R_{t-1}|-b_t \le \Phi_{t-1}+a_t-b_t.
$$

The equality uses the restricted eviction rule. Updating the virtual set introduces at most $a_t$ missing items. Starting from identical full caches, every prefix therefore satisfies

$$
\sum_{t\le m} b_t+\Phi_m\le\sum_{t\le m}a_t.
$$

The guarantee compares cumulative admissions with the virtual **first pass using the same pins**. It permits extra loads on an individual call when a previously skipped ID is finally needed. The comparison does not bound delay, and pinning can itself change costs relative to ordinary replacement. The proof fails if another request or a prefetcher can evict protected items. The current physical policy is a simulator. No replacement changes are installed in the server.

### Do the extra requests require new weights?

The [cache simulation](../benchmarks/results/epoch_cache.json) starts each prompt with the most frequently requested experts from the arithmetic training probe. It omits prefill and any other traffic. We replay all recorded calls separately on each trajectory. Within one line, all policies receive the same native and first-pass lists. The ordinary replacement columns use the first pass directly, the invocation-local decisions or the committed-group decisions. Protected runs the virtual policy on the first pass and pins the committed cold IDs. Coupled serves the committed-group decisions from the physical cache with the same capacity. The last column counts calls with more loads under Coupled than Protected.

The first budget uses the 7,040-slot logical roster as its initial cache. Per-layer capacities vary from 112 to 256. The second budget uses only 90 initial slots per layer, 3,600 in total. Holding the logical roster fixed in this second comparison isolates pressure on the replacement rule. LFU discounts counts by 0.96 per invocation. Numbers are simulated expert admissions.

| Slots | Input trace | Policy | First | Reset | Carry | Protected | Coupled | More on call |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 7,040 | Reset, usual | LRU | 12,732 | 12,668 | 12,613 | 12,732 | 12,529 | 65 |
| 7,040 | Reset, usual | LFU | 12,718 | 12,645 | 12,594 | 12,718 | 12,512 | 62 |
| 7,040 | Carry, usual | LRU | 12,313 | 12,205 | 12,150 | 12,313 | 12,076 | 83 |
| 7,040 | Carry, usual | LFU | 12,298 | 12,192 | 12,141 | 12,298 | 12,068 | 81 |
| 7,040 | Reset, short | LRU | 12,537 | 12,495 | 12,372 | 12,537 | 12,299 | 99 |
| 7,040 | Reset, short | LFU | 12,499 | 12,458 | 12,324 | 12,499 | 12,254 | 98 |
| 7,040 | Carry, short | LRU | 12,075 | 12,043 | 11,924 | 12,075 | 11,844 | 111 |
| 7,040 | Carry, short | LFU | 12,038 | 12,005 | 11,885 | 12,038 | 11,814 | 113 |
| 3,600 | Reset, usual | LRU | 53,364 | 52,229 | 51,552 | 53,364 | 51,368 | 71 |
| 3,600 | Reset, usual | LFU | 51,798 | 50,722 | 50,104 | 51,781 | 49,892 | 83 |
| 3,600 | Carry, usual | LRU | 53,485 | 52,388 | 51,660 | 53,485 | 51,497 | 79 |
| 3,600 | Carry, usual | LFU | 51,814 | 50,742 | 50,142 | 51,788 | 49,841 | 69 |
| 3,600 | Reset, short | LRU | 52,163 | 51,645 | 50,292 | 52,163 | 50,144 | 135 |
| 3,600 | Reset, short | LFU | 50,558 | 50,064 | 48,920 | 50,559 | 48,742 | 124 |
| 3,600 | Carry, short | LRU | 51,840 | 51,408 | 50,100 | 51,840 | 49,953 | 133 |
| 3,600 | Carry, short | LFU | 50,006 | 49,612 | 48,468 | 50,002 | 48,247 | 133 |

Every additional cold ID hit the protected physical cache, including all 9,200 on the short Carry trace. At most 19 prior cold IDs were pinned in any layer. Proposals and pins together required at most 47 slots. Even when committed groups increase the number of cold requests counted per call, a replacement policy can keep some of these experts resident. On the usual Carry trace with 7,040 slots, switching from ordinary LRU on the same final decisions to the coupled policy saves 74 admissions out of 12,150.

The prefix guarantee does not smooth call latency. On that same trace 83 calls incur more loads than their protected reference. Across the tighter-budget runs an individual call can incur eight more. The measurements below use a different policy. Timing this coupling would require measuring both the metadata path and delayed reads under changing pressure.

### Bound extra admissions on every interval

Prefix dominance permits deferred misses to accumulate. A later verification can pay for many of them at once. An implementation may prefer to give up some savings in exchange for a limit on these bursts.

Number the layer visits in serving order, including rejected work. Keep the **total** number $H$ of virtual entries missing from physical memory across all layers at most $B$. Both caches start identical. Suppose a visit to one layer starts with $H\le B$. Update its virtual set and admit its mandatory final demands as before. If the provisional total is $\widetilde H$, also admit

$$
q=(\widetilde H-B)_+
$$

of the current layer's new virtual faults still missing in the physical cache. Among these we choose the most recently used in actual demands, breaking ties by ID. We charge every such read. Only a new virtual fault can increase the missing count. Thus $\widetilde H-H$ is at most the number of these candidates, and there are enough even when all previous debt belongs to another layer. The same eviction rule still works since each additional ID belongs to the new virtual set.

Writing $a_i$ for the virtual loads and $b_i$ for **all** physical loads at visit $i$, each extra purchase increases $b_i$ by one and reduces $H_i$ by one. The original potential inequality therefore gives, for *every* interval $[s,t]$,

$$
\sum_{i=s}^{t}(b_i-a_i)\le H_{s-1}-H_t\le B.
$$

The prefix bound remains zero. At $B=0$ the two caches agree after every visit. With no limit we recover the original policy. The [three-call test](../tests/test_epoch_cache.py) attains the bound. In each of $L\ge B$ layers start with three hot experts, select one expert per input and reset every two committed inputs. The first call admits a cold expert and evicts hot expert $x$. On the second call the first pass requests $x$, while recovery selects the previous cold expert again. The bounded policy buys back $x$ in $L-B$ layers. On the third call the new group needs $x$ everywhere. The reference hits in every layer and the physical policy incurs exactly $B$ more admissions.

[The replay](../luckyroute/epoch_cache.py) vectorizes the sequential decision. Let $\delta_j$ denote a layer's change in missing entries before extra purchases, and $H_0$ the total at entry to the call. Cumulative extra purchases through layer $i$ are

$$
Q_i=\max_{1\le r\le i}\left(H_0+\sum_{j=1}^r\delta_j-B\right)_+ .
$$

Buy $Q_i-Q_{i-1}$ at layer $i$, with $Q_0=0$. A later layer that releases a slot cannot pay for an earlier one. The implementation checks the balance after **each layer**. To compare against a reference that does not protect pins, add the largest positive interval excess of the protected virtual policy over that reference on the same trace. This last quantity is empirical. The bounds concern unit admissions, not elapsed time or SSD traffic.

**What a cap costs.** The table follows the same 666 ordinary Carry calls under LRU. “Extra” counts physical purchases above Protected. For a single call it sums over layers. For an interval it maximizes over every contiguous set of layer visits **within a prompt**. A purchase made to meet the cap already appears in total admissions. We replay every policy from an identical initial state.

| Slots | Limit $B$ | Total admissions | Bought to meet limit | Calls with extra | Max extra per call | Max extra on any interval | Peak missing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7,040 | 0 | 12,313 | — | 0 | 0 | 0 | 0 |
| 7,040 | 1 | 12,296 | 362 | 14 | 1 | 1 | 1 |
| 7,040 | 4 | 12,256 | 294 | 38 | 2 | 3 | 4 |
| 7,040 | 16 | 12,148 | 114 | 68 | 3 | 5 | 16 |
| 7,040 | None | 12,076 | 0 | 83 | 6 | 10 | 39 |
| 3,600 | 0 | 53,485 | — | 0 | 0 | 0 | 0 |
| 3,600 | 1 | 53,453 | 2,306 | 3 | 1 | 1 | 1 |
| 3,600 | 4 | 53,337 | 2,166 | 20 | 1 | 2 | 4 |
| 3,600 | 16 | 52,923 | 1,672 | 50 | 3 | 5 | 16 |
| 3,600 | None | 51,497 | 0 | 79 | 8 | 9 | 107 |

At 7,040 slots, limiting the excess to one preserves 17 of the 237 saved admissions. The 362 proactive purchases displace some later demand. At 3,600 slots the peak debt reaches 107 without a cap, yet the observed excess on any interval is at most nine. Many missing IDs expire before reuse. The potential gives a conservative guarantee. It bounds neither wall time nor traffic relative to **unprotected** replacement. In the smaller LFU cache, pinning alone costs up to five extra loads on an interval in this trajectory, even though it saves 26 overall. The [per-prompt records](../benchmarks/results/epoch_cache.json) include all four trajectories and both replacement rules.

### Renew access on each use

A fixed group forgets everything at a multiple of eight. An expert selected on input eight can be unavailable at input nine, even when the two inputs share a verification call. The [rolling rule](../luckyroute/rolling_reuse.py) instead grants an expert another $h$ positions each time the route selects it. Repeated use can keep it eligible for a whole sequence. Only retained inputs update the next call's history.

Keep the proposal roster fixed. The first pass includes all native residents and some native cold experts, filling other slots with resident substitutes. Use the native order for both lists. At a given position, keep all native experts that are in the proposal or were selected in the preceding $h$ positions. Fill the remaining places with the highest ranked substitutes. This is the only change to the decisions. The policy still pays for every speculative position processed.

**What is preserved?** Fix a stream of native and proposed lists. By induction the rolling decisions depend only on the preceding committed history and the current lists. Provisional rows in the same call behave like a continuation of this stream until the first rejection. Discard the rejected suffix. Repartitioning the same retained stream cannot change its selections. At $h\ge7$ every cold purchase still visible under eight-position groups also remains eligible here. It was a native ID in a proposal and therefore survived its own recovery. Increasing the horizon preserves every previously selected native ID by the same induction. This gives a superset of native IDs on each fixed row, with fewer or equal substitutes. It gives no ordering of downstream language quality or loads on a new model trajectory.

**Parallel verification.** With a call of at most eight inputs, $h\ge7$ ensures that a purchase or renewal cannot expire inside that call. The Metal kernel stores three eight-bit masks for each cold expert in a single 32-bit word.

- $P$ marks the positions that request the expert in the first pass.
- $N$ marks all positions where it is native.
- $A$ marks the positions covered by the history at entry. A previous selection of age $a$ covers offsets $t$ with $a+t\le h$, counting from zero.

All writes are atomic OR operations before a barrier. In the final pass a native cold expert is visible at offset $t$ if $P\lor(N\land A)$ has a set bit at or before $t$. An early appearance covered by history therefore renews access even for later offsets outside $A$. No thread needs to observe another row's partial update. The single table costs 1,536 bytes per threadgroup at 384 experts. For longer teacher-forced spans, native appearances split into runs wherever the gap exceeds $h$. An appearance is selected if the latest purchase is at least as recent as the start of its run. Three cumulative maxima compute that test without a recurrence over the selected rows.

**What locality means here.** [SpecMD](https://arxiv.org/abs/2602.03921) studies eviction and stale cache entries. [Dong and colleagues](https://arxiv.org/abs/2612.13265) measure how predictable future expert choices are at several distances. A horizon here controls how long a past use authorizes a substitution. It does not predict that the expert will be needed. We measure replacement traffic separately because even frequent recent appearances need not justify keeping a weight in memory.

**Choosing a horizon.** Protect the cold IDs selected in the last $h$ retained rows. At most $hk$ entries are pinned per layer. The first-pass union in a call of width at most $w$ needs at most $wk$ further slots. For $C\ge(h+w)k$ the protected-cache proof above applies. Any additional cold request is already present. Previously pinned items can leave the set even after a rejection, but only as their last retained use ages out. At $w=8$ we test a common horizon of seven and a layer-specific $h=\lfloor C/k\rfloor-8$, ranging from 10 through 34. Retaining the full earlier span is an additional quality control with no such slot guarantee. Pinning and eviction remain separate from the measured serving path.

**Fixed gates, CPU replay.** One way to tell whether the extra cold IDs will be expensive is to count them twice. First count every distinct nonresident ID requested by each layer in each verification, including rejected work. Then count which IDs must actually enter a cache that persists across calls. These two measurements move in opposite directions in the [recorded Carry trajectories](../benchmarks/results/rolling.json). Each run starts with 7,040 slots. The first column of counts uses only retained positions and counts individual native experts missing from the final selections.

| Schedule | Rule | Omitted | Cold requests | Peak pins in one layer | LRU loads | LFU loads | Coupled LRU | Coupled LFU | Offline loads |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Usual | Group of eight | 75,115 | 52,225 | 17 | 12,150 | 12,141 | 12,076 | 12,068 | 8,203 |
| Usual | Last seven | 61,331 | 60,745 | 19 | 12,005 | 11,992 | 11,874 | 11,872 | 8,201 |
| Usual | By capacity | 52,184 | 69,239 | 29 | 11,895 | 11,878 | 11,729 | 11,722 | 8,200 |
| Short | Group of eight | 75,115 | 59,818 | 19 | 11,924 | 11,885 | 11,844 | 11,814 | 8,036 |
| Short | Last seven | 61,331 | 71,147 | 20 | 11,778 | 11,754 | 11,650 | 11,626 | 8,037 |
| Short | By capacity | 52,184 | 80,244 | 29 | 11,658 | 11,631 | 11,514 | 11,488 | 8,036 |

On the usual schedule the capacity rule restores 22,931 more native selections and adds 17,014 cold requests relative to fixed groups. Every extra request beyond the first-pass union hits a protected entry under coupling. Even ordinary LRU admits 255 fewer experts here. Offline replacement with future knowledge improves by only three loads. The gap points to an interaction with eviction order. There is no general monotonicity claim for physical loads.

For each horizon, all eight pairs match in the ordered lists retained under the two schedules. The [reference check](../scripts/replay_rolling.py) also removes call boundaries and reconstructs all retained decisions from single rows. Both comparisons condition on previously measured gate lists and acceptance lengths. They cannot tell whether running the new decisions inside the model would have produced those lists.

**Device check.** The [kernel tests](../benchmarks/results/rolling_metal.json) cover 5,280 cases and 23,760 row positions across the two recovery rules. Half the cases use strided inputs. All ordered IDs match the NumPy reference. The weights agree bit for bit with the serving weight calculation on the same selected IDs.

### Teacher-forced rolling evaluation on Apple M2 Ultra

Teacher-forced GPU forwards on Apple M2 Ultra evaluate sixteen disjoint 512-target WikiText-2 spans (176 complete DeepSeek-V4.1 forwards), while cold logical requests and replacement loads come from CPU simulation. Forward KL measures $D_{\mathrm{KL}}(P_{\mathrm{exact}} \parallel P_{\mathrm{policy}})$ using exact teacher log-probabilities as the reference. Results are recorded in [rolling summary](../benchmarks/results/rolling_summary.json) and [rolling plan](../artifacts/rolling_plan.json), distinct from the earlier eight-prompt CPU replay.

| Text policy | History | PPL | KL | TV | Cold requests | LRU loads | LFU loads | Offline loads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | None | 4.1026 | 0.0000 | 0.0000 | 586,413 | 117,681 | 115,653 | 73,398 |
| Uniform | First pass | 4.8917 | 0.2579 | 0.2831 | 241,327 | 70,697 | 69,017 | 38,181 |
| Uniform | Fixed groups | 4.7407 | 0.2115 | 0.2270 | 240,861 | 67,390 | 66,219 | 37,301 |
| Uniform | Last seven | 4.5814 | 0.1783 | 0.1736 | 276,820 | 64,733 | 63,659 | 36,826 |
| Uniform | By capacity | 4.4721 | 0.1572 | 0.1389 | 324,054 | 62,699 | 61,889 | 36,433 |
| Uniform | All preceding | 4.3683 | 0.1355 | 0.0921 | 414,420 | 58,683 | 58,447 | 35,992 |
| TV | First pass | 4.3577 | 0.1297 | 0.1524 | 370,860 | 96,930 | 94,484 | 53,356 |
| TV | Fixed groups | 4.2665 | 0.1014 | 0.1061 | 369,480 | 92,239 | 90,360 | 52,180 |
| TV | Last seven | 4.2442 | 0.0903 | 0.0782 | 396,144 | 88,653 | 87,412 | 51,460 |
| TV | By capacity | 4.2167 | 0.0839 | 0.0581 | 434,766 | 86,338 | 85,293 | 51,072 |
| TV | All preceding | 4.1698 | 0.0730 | 0.0261 | 513,297 | 81,930 | 81,415 | 50,688 |

Under the primary Uniform penalty policy (0.41), capacity-aware horizons (10 to 34) lower perplexity relative to fixed groups of eight input positions (6 experts per input) from 4.7407 to 4.4721 (-5.66571%, 95% paired-span percentile bootstrap [-8.10974, -3.39736]%, 10,000 resamples), still above Original (4.1026). As a secondary comparison under bounded gate total variation, capacity horizons lower perplexity from 4.2665 to 4.2167 (-1.16692%, 95% CI [-2.19305, -0.17091]%). Fixed token inputs allow hidden states to diverge across policies without implying live generation or latency behavior.

Logical cold requests and CPU replacement loads reverse rank because they measure different sets and accounting scopes. Cold requests count distinct nonresident expert IDs outside each layer block's fixed logical roster, rising under Uniform from 240,861 to 324,054 (ratio 1.34540, 95% CI [1.33301, 1.35764]). Stateful CPU replacement resets per span with free initial placement and unit load costs in decayed LFU (0.96), lowering loads from 66,219 to 61,889 (ratio 0.93461, 95% CI [0.92878, 0.94047]), LRU from 67,390 to 62,699, and offline from 37,301 to 36,433. Changing the history can change both which experts are requested and when. A logical request can hit a previously loaded slot in the simulation. These counts exclude prefill and rejection and do not measure physical I/O or latency.

### Planned Evaluation: Does Longer History Help During Generation?

Fixed inputs would not price changes to generated lengths and verifier acceptance, so a prospective live comparison is proposed.

This protocol would compare rolling minus fixed groups on **correct answers per minute** across all scored requests, including cuts and errors, excluding warmup and process setup. The corpus would comprise 144 GSM8K main training questions sampled without replacement into 12 batches of 12, disjoint by item and prompt from prior calibration, pilot, entry, replay, and startup sets. Each policy would start a fresh process for each batch and use one excluded warmup. Each response would have a 448-token cap. Neither policy would pin physical slots. Fixed groups would restart history at boundaries of eight committed inputs. Rolling reuse would use the preceding $\lfloor C_\ell/6\rfloor-8$ inputs (10–34), with policy orders randomized six each via [bench_renewal.py](../scripts/bench_renewal.py) and [renewal_plan.json](../artifacts/renewal_plan.json).

The primary analysis would retain the two-sided exact test over 924 balanced permutations under no direct or carryover swap effect. Secondary diagnostics would report a 95% paired batch bootstrap, positions 1–2 versus 3–12 after warmup, and swap sensitivity dropping any batch where either process rises by +1024 MB or more. The main estimate would include these batches. The sensitivity check would not disentangle system load from a policy effect.

### Keep distinct experts instead of a fixed number of rows

A time window spends the same history on a row with six new credits as on a row with none. We can instead protect up to $p$ **distinct cold IDs** in each layer. The [technical note](paper/credit_capacity.pdf) gives the proofs, the [online rule](../luckyroute/pin_reuse.py) updates one budget, and the [curve solver](../luckyroute/pin_curve.py) evaluates all budgets at once.

At each row read the previous credits simultaneously. Select every cold native ID either paid for now or retained from earlier. Keep the resident natives and fill in key order from the proposed resident substitutes. Move the selected cold IDs to the front in native order and truncate after $p$ distinct IDs. Only the state after the common retained prefix is visible to the next call. With $p\le C-wk$ every new request beyond the proposals can hit a protected entry. This condition holds even for a full rejected suffix. Retention can still change which future requests miss.

**How much room is left?** Consider a proposal at $s$ followed by unpaid appearances $t_1,\dots,t_m$ before the next proposal for that ID. Choosing to restore the first $j$ consumes one slot between $s$ and $t_j$ and earns $j$. No strategy can drop and later revive a credit without another purchase. Make an arc of capacity one to enter the purchase, with exits to the possible last hits. The minimum cost of $p$ units of timeline flow gives the offline optimum. The online solver instead maintains the minimum capacity for each credit under a common priority order. Only purchases can reset that minimum to one. Both algorithms count omissions of native IDs in retained inputs.

On the [matching verifier trajectories](../benchmarks/results/pin_curve.json), unlimited history could recover 47,145 of the 90,276 omitted native IDs. The other 43,131 have no earlier purchase. Recency needs 14, 20 and 32 slots per layer to recover 90%, 95% and 99% of this total. The offline optima need six, eight and 13. With each layer capped at its physical capacity minus 48, recency still misses two possible restorations. Offline selection recovers all of them with a common cap of 24.

| Pin limit | Omitted, recency | Omitted, offline | Cold requests | Unprotected LRU | Protected LRU | Protected LFU | Offline loads |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 90,276 | 90,276 | 46,453 | 12,313 | 12,313 | 12,298 | 8,206 |
| 6 | 57,331 | 47,467 | 64,784 | 12,016 | 11,876 | 11,876 | 8,202 |
| 12 | 49,076 | 43,753 | 72,349 | 11,858 | 11,694 | 11,687 | 8,201 |
| 24 | 44,415 | 43,131 | 77,120 | 11,742 | 11,576 | 11,569 | 8,198 |
| 48 | 43,171 | 43,131 | 78,382 | 11,682 | 11,520 | 11,509 | 8,193 |
| $C-48$ | 43,133 | 43,131 | 78,420 | 11,699 | 11,557 | 11,563 | 8,196 |

Both omission columns use the same retained inputs under either schedule. The remaining columns use recency on the usual schedule **including rejected inputs**, with fixed cache capacity. Offline loads minimize simulated weight admissions for that demand stream. The offline omission column instead minimizes substitutions. At 48 pins, 40 possible restorations remain. Raising the limit to $C-48$ restores another 38 and adds 37 simulated admissions with protected LRU. The two objectives can disagree even at constant total cache size.

**Allocation and priority.** A paid hit is already available whether or not it was pinned. We test whether past unpaid appearances better predict the value of a pin. The [priority experiment](../benchmarks/results/pin_priority.json) varies the window between eight and 32 rows and the weights on purchases and unpaid appearances between $(1,1)$, $(0,1)$ and $(1,2)$. All appearances count, including misses. Ties use recency and native order. For each held-out group we fit integer limits from the remaining groups using the [existing allocation solver](../luckyroute/joint_allocator.py). The total protection budget stays fixed at 480 across 40 layers, with up to 48 per layer. Physical capacities do not move. The text comparison takes the first 64 positions of 16 archived WikiText-2 passages and constructs proposals under the same penalty of 0.41. Each group starts empty.

| Fixed list inputs | Recency, 12 each | Recency, fitted | Weighted, 12 each | Weighted, fitted |
|---|---:|---:|---:|---:|
| Eight verifier prompts | 49,076 | 48,198 | 48,352 | 47,467 |
| Sixteen text passages | 57,547 | 56,476 | 57,204 | 56,250 |

The counts are omitted native IDs. Fitting the recency limits helps on every held-out group. Weighted uses 32 rows and twice the weight for an unpaid appearance. Switching from fitted recency to fitted weighted priority removes another 731 omissions on the verifier lists and 226 on the text lists. At twice the budget those savings fall to 20 and eight. These are exploratory comparisons on fixed lists. Reusing the same groups to study several rules limits what can be inferred about a new workload.

**Metal agreement.** The [device implementation](../luckyroute/pin_metal.py) keeps one 32-bit rank per expert. It records each selected cold ID and its previous rank in one 32-bit word. After acceptance a second kernel applies only the retained updates across all layers. At 40 layers with 384 experts each, one rank snapshot needs 61,440 bytes. A full eight-input move log needs 7,680 bytes at six choices per position. These are payload sizes.

On an M2 Ultra the [synthetic check](../benchmarks/results/pin_metal.json) exercises 2,020 layer calls at 10,504 positions with Uniform and Parallel. Ordered IDs agree with the CPU implementation. The serving weight calculation on those IDs agrees bit for bit. Enumerating every retained length, including zero, gives 12,524 matching layer rank vectors. Peak MLX allocation in each test is 444,752 bytes. The check does not load a model or time the service. It covers recency, while the weighted priorities above remain CPU experiments.

### Protect credits in the loader

A credit is permission to restore a routed expert. Protecting its slot is a separate decision. With two physical slots initially holding $x,y$, purchase cold expert $a$ once, then use $x,y,x,y,\ldots$ indefinitely. If there are no other cold purchases, protecting the newest cold expert leaves only one slot for $x,y$. Ordinary replacement with hindsight can serve the entire sequence in two loads.

The [isolated adapter](../luckyroute/pin_runtime.py) tests this distinction on a single greedy stream. It uses the selected IDs that the loader already receives on the host, including positions that will eventually be rejected. At commit it updates a reference list from the retained prefix. The **ordinary** arm records the list without using it for replacement. The **protected** arm excludes every incoming credit from the loader's victim choices until the call ends. Both run the same device policy with a fixed logical mask, the same uniform penalty and a limit of 48 distinct cold IDs per layer. The smallest physical cache holds 112 experts. This leaves room for a full eight-input call with six selections per input even if none overlap the credits. The adapter does not fetch weights on its own.

The [protocol](../artifacts/pin_serving_plan.json) reserves two questions for a compatibility check and 96 more GSM8K questions for measurement. These are disjoint from the three earlier arithmetic tests. Each group of eight runs once per policy in a separate process, with the same excluded warm-up. A third arm uses protection and allows only one draft. The twelve groups use all six policy orders twice. The primary comparison subtracts ordinary from protected verifier misses, with the usual draft schedule in both. Holding the short arm's position fixed gives 216 possible assignments with the same order counts. The two-sided randomization test assumes that switching the labels affects neither the current nor any later outcome under the sharp null.

The [binary records](../artifacts/pin_serving.zip) store initial residency, ordered selections, eviction victims and the width and retained length of each call. The [auditor](../scripts/summarize_pin_serving.py) reconstructs the physical set and the credit order before counting every miss. It checks the loader's per-call deltas and separately compares them to whole-request counters. The primary count includes rejected work. Whole-request counters also include prefill. Neither measures drive traffic. The extra bookkeeping precludes conclusions about latency.

**What changed on the M2 Ultra?** The [measured counts](../benchmarks/results/pin_serving_summary.json) cover the 96 questions in each arm. A lookup counts a distinct ID within one layer and one verifier call. All columns except the last describe the verifier. A pin lookup requests an ID on the incoming credit list, even in the ordinary arm.

| Live policy | Calls | Verified | Dropped | Lookups | Misses | Pin lookups | Pin misses | Whole-request misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 4,960 | 19,319 | 3,388 | 3,016,639 | 90,414 | 54,467 | 1,072 | 275,641 |
| Protected | 4,960 | 19,316 | 3,385 | 3,016,339 | 90,464 | 54,462 | 0 | 275,889 |
| Protected, short | 8,647 | 17,293 | 1,362 | 3,439,377 | 86,536 | 61,202 | 0 | 269,686 |

**All 1,072 credit misses disappeared.** Other misses increased by 1,122, including 1,063 more misses on the logical roster. The net difference was $+50$ across 12 groups, with individual group totals from $-44$ to $+31$. Of the 216 allowed assignments, 136 were at least as extreme in absolute value ($p=0.630$). There is little evidence here for a reduction in total misses. Omitting any one group gives a net difference between $+19$ and $+94$.

All three arms agreed on response fingerprints and retained expert sequences for all 96 questions. Each produced 90 correct answers and five truncations. Under the usual schedule 95 pairs also had identical call partitions and selected IDs including rejected work. The ordinary and protected workers had identical cache membership after prefill on all 12 first questions and on **none** of the 84 later ones. The first questions contributed $-44$ misses and the rest $+94$. Changing the draft schedule under protection adds 3,687 calls and reduces verifier misses by 3,928. It also changes the work per call. This comparison cannot tell us which schedule is faster.

The engine sometimes copies a long span from the context. One proposal in each usual arm and three in the short arm exceeded eight inputs before clipping. All five were copies. We clipped proposals and associated state before verification. The host also reported a swap increase of about 1.7 GB in one protected run. We retain every assigned group in the count comparison.

### Limit the cost of optional protection

**Compulsory protection.** For the recorded demands $D_t$ of one layer let $P_t$ be the list protected on entry, treated as a set. Start with no pins. A pin kept for next time was already protected or was selected in this call, so $P_{t+1}\subseteq P_t\cup D_t$. The optimal offline load count is exactly the cost of farthest-in-future replacement on $D_t\cup P_t$ with simultaneous service. Every extra ID in that union is a hit by induction. This also works when protecting just the first few ranks of the recency list. Truncating the physical list here leaves routing unchanged.

**Optional protection.** The [interval rule](../luckyroute/interval_guard.py) permits a credit to remain valid after its weight leaves the cache. A later use pays for the reload. It compares against an ordinary lazy cache on exactly the same demands, with identical initial contents. Number layer visits in order. Let $s$ be the largest excess load count over the reference on any suffix so far, including the empty suffix. Let $h$ be the total number of reference residents missing from the actual caches, summed across layers. Require

$$
 s+h\le L.
$$

Why count $h$? If all displaced reference residents are requested next, the reference can hit throughout while we incur at least $h$ additional loads. Without restrictions on future bundles this makes the test necessary. It is also sufficient. At each visit update $s$ by adding the difference in demand misses and flooring at zero. Compare the updated reference to the actual cache after adding the current demand, **before** eviction. Call the resulting number of missing reference residents $h^0$. Evicting an ID still in the reference increases $h^0$ by one. A displaced reference ID requested now can increase $s$ by one, but also disappears from the missing set. Therefore at least zero and at most $L-s-h^0$ of our victims may belong to the updated reference. Evicting outside it is always feasible.

The rule first minimizes the number of active credits evicted, then prefers newer credits. At equal priority it prefers to evict outside the reference, breaking remaining ties by least recent demand and ID. The [proof](paper/credit_capacity.pdf) gives a minimum-cost choice for each visit and a guarantee on **every** interval. The check differs from [limiting deferred reads](#bound-extra-admissions-on-every-interval). It compares with ordinary replacement on the same selected IDs, uses no advance reads, and shares one limit across layers. It also differs from [prediction budgets in paging](https://arxiv.org/abs/2606.01342), which relate worst-case misses to an offline optimum.

The [replay](../scripts/replay_interval_guard.py) feeds the ordinary loader's observed victim choices to a simulated controller one visit at a time. It does not look ahead. Each question begins with its own measured contents. Limits hold within each question, with no claim across intervening prefill or changes in generated responses. A deployment would need to maintain the reference policy's metadata as well as the actual cache.

**Holding demand fixed.** On the ordinary arm's recorded inputs the unconstrained offline minimum is 74,487 loads. Mandatory protection of all 48 ranks raises it to 74,602. On the protected arm's own inputs the corresponding minima are 74,411 and 74,520. Thus the measured difference of 50 equals $-76$ from the change in the unconstrained minimum, $+109$ from the constraint on the protected trace and $+17$ from the change in each policy's gap to its own minimum. This is an accounting identity. Both starting state and demands can change.

The [CPU simulation](../benchmarks/results/interval_guard.json) below keeps the ordinary inputs and starting states throughout. Change subtracts ordinary misses. Fewer and More count questions. Worst excess takes the maximum extra loads on any contiguous interval of layer visits within a question.

| Shared limit | Misses | Change | Pin misses | Pin victims | Fewer | More | Peak $s+h$ | Worst excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 90,414 | 0 | 1,072 | 2,853 | 0 | 0 | 0 | 0 |
| 1 | 90,400 | -14 | 1,000 | 2,759 | 28 | 36 | 1 | 1 |
| 4 | 90,382 | -32 | 833 | 2,443 | 33 | 43 | 4 | 4 |
| 16 | 90,405 | -9 | 389 | 1,540 | 29 | 51 | 16 | 15 |
| 64 | 90,731 | 317 | 29 | 347 | 23 | 59 | 64 | 35 |
| 256 | 90,826 | 412 | 0 | 0 | 22 | 60 | 121 | 57 |
| None | 90,826 | 412 | 0 | 0 | 22 | 60 | 121 | 57 |

Giving credits absolute priority can make replacement worse. With no interval limit, simulated credit misses fall to zero yet the total rises by 412. This policy uses the ordinary trace, allowing a different tie break among the remaining victims from the live loader. A limit of four saves 32 loads overall but increases loads on 43 questions. These small savings suggest changing what the guard prefers to protect.

### Protect residents with a high probability of reuse

A credit can survive without being used again. The [forecast](../luckyroute/eviction_forecast.py) asks a different question about each eligible victim. Will any verifier input in the next eight calls of this request need the expert? This horizon counts calls, including their rejected inputs. It differs from the eight **committed positions** used by the grouping rule.

[Hawkeye](https://www.cs.utexas.edu/~lin/papers/isca16.pdf) and [learned eviction for offloaded experts](https://arxiv.org/html/2611.15842v1#A3) use the decisions of an offline cache as labels. Here the labels come directly from future demands on a separate training trace. They do not require running a replacement policy. We use the usual draft schedule on eight prompt traces with committed groups. At every call, exclude the current demand from the candidates and form a binary outcome per remaining ID, resident or absent. Termination ends the horizon. Pool the counts in a 560-entry table indexed by

- Membership in the fixed logical roster.
- Rank octile by GSM8K **training** block count within the layer, breaking ties by ID.
- Number of calls since last use, with cutoffs at 1, 2, 4, 8 and 16 and a separate never-used bin.
- Number of preceding calls that used the ID, with cutoffs at 0, 1, 3 and 7.

The rate pooled across octiles receives one positive and one negative pseudocount. Give each cell 32 additional examples with that pooled rate. Round the result to units of $1/1024$, breaking ties upward. At evaluation time, history is empty at the first verifier call of each question. Only observed IDs update it. No prior question can change the lookup table.

**When to abstain.** Choose the admissible victim set $V$ of size $m$ with the smallest sum of forecast probabilities plus a premium $\lambda$ per victim in the updated reference set $B'$. Start from the $m$ lowest-scoring candidates outside $B'$. Replace the most expensive of these with the cheapest inside candidate if the drop in score strictly exceeds the premium. Repeat until the interval budget binds, no candidate is left or the improvement is too small. Equal scores within a class favor evicting the least recently requested ID, then the smaller ID. This is the exact optimum for one decision. If all conditional probability errors are at most $\epsilon$, then the expected number of victims requested again falls by at least $\lambda-2\epsilon$ per exchange relative to this step's fallback. The [proof](paper/credit_capacity.pdf) needs no independent requests. A saved resident may leave before its next use, so the guarantee on actual loads still comes from the interval check.

**Evaluation.** The [replay](../scripts/replay_eviction_forecast.py) uses the 96 ordinary-arm traces. Every policy receives the same initial physical occupancy, the complete demands for the current call, and the same capacity. The primary design uses $L=16$ across all 40 layers within each question and $\lambda=1/16$. These values were chosen before collecting the 96 questions. The comparison varies the budget and premium separately. At the same budget, alternative retention values are the logical membership bit, raw training block counts, last visit and cumulative visits in this question. The unguarded controls use no reference victims. They use recency, resident counts decayed by 0.96 per visit, or the same forecast. LFU starts each resident at one, clears the count on admission and increments once per demanded ID. Each control fills empty slots first.

To check the forecast margin after the replay we count how often an exchanged ID reappears within the horizon. For the IDs spared by an exchange we also sum the forecasts at the decision time. We repeat this calculation on the IDs evicted in their place. These are local comparisons to the same cache's fallback. The reference policy may be in a different state. Only the complete replay measures the change in simulated admissions.

**Forecast results in [CPU replay](../benchmarks/results/eviction_forecast.json).** The first seven rows share the limit of 16 except for the loader itself. Only Forecast charges the premium among those seven. Uncapped removes the limit but retains the reference policy in the objective. Free also removes the premium. Independent policies do not observe reference victims. All changes use the original loader as the baseline.

| Eviction priority | Misses | Change | Fewer | More | Worst excess |
|---|---:|---:|---:|---:|---:|
| Loader | 90,414 | 0 | 0 | 0 | 0 |
| Logical roster | 89,446 | -968 | 94 | 2 | 3 |
| Training counts | 89,552 | -862 | 90 | 1 | 13 |
| Recency | 90,209 | -205 | 30 | 52 | 15 |
| Frequency | 90,184 | -230 | 32 | 54 | 15 |
| Forecast, no premium | 89,426 | -988 | 94 | 0 | 2 |
| Forecast | 89,209 | -1,205 | 95 | 0 | 2 |
| Forecast, uncapped | 78,838 | -11,576 | 96 | 0 | 5 |
| Forecast, uncapped and free | 78,266 | -12,148 | 96 | 0 | 10 |
| Independent LRU | 106,565 | 16,151 | 12 | 84 | 526 |
| Independent LFU | 106,474 | 16,060 | 12 | 84 | 524 |
| Independent forecast | 78,300 | -12,114 | 96 | 0 | 10 |

The primary rule saved 1,205 of 90,414 loads (1.33%). It improved 95 questions and tied once. All twelve groups improved, and removing one group left savings between 1,082 and 1,134. The largest excess in any interval was two loads. The membership bit alone saved 968. The combined comparison changes both the priority and the premium. With no premium the forecast saved 988. Simply increasing the interval limit from 16 to 64 with the premium fixed saved 4,400 loads in total.

In the 2,622 exchanges under the primary rule the spared IDs returned 391 times within eight calls. The displaced IDs returned 28 times. The forecasts summed to 243.9 and 25.0 expected returns respectively. The table substantially underestimated reuse among the spared IDs. An exchange can affect many subsequent decisions. The difference of 363 local returns does not explain all 1,205 saved loads.

**A simpler candidate for the loader.** Ranking eligible victims directly by forecast, then by oldest use and ID, saved 12,114 loads (13.4%). It improved all 96 questions. The independent LRU and decayed LFU controls added over 16,000 loads each. The independently ranked forecast has no universal interval guarantee, even though its worst observed excess was ten. These traces start afresh from the ordinary arm after each prefill. Using this replacement policy between actual calls can also change the next question's starting state.

### Bound the savings under a shared interval limit

There are two reasons a guarded policy can miss the ordinary offline optimum. A future hit may need a slot reserved many calls in advance. Even after that hit, a missing reference resident can still occupy part of the budget.

**How to count opportunities.** Number every layer visit in execution order. If the reference evicts expert $x$ at visit $i$ and next requests it in the same layer at visit $j$, make a half-open interval $[i,j)$. A reference miss that hits in our cache requires the expert to have survived continuously since that eviction. Both caches start together and bring in weights only on demand. They have equal occupancy. At any cut the number of experts held only in our cache therefore equals the number $h$ missing from it. For a policy satisfying $s+h\le L$ the corresponding intervals can overlap at most $L$ times.

Let $K(L)$ denote the maximum number of intervals at this depth, counting multiplicities. This is a [classical interval coloring problem](https://www.martincarlisle.com/publications/kcoloring.pdf). The [implementation](../luckyroute/eviction_intervals.py) scans starts and rejects the active interval with the latest end on overflow. Each return gives at most one favorable hit. If the reference incurs $R$ misses and the unconstrained optimum is $M$, net savings cannot exceed $\min(K(L),R-M)$. Take this minimum **within each question**, before summing across questions. This bound needs the state invariant. Observing a small excess on the particular trace does not suffice. See the [proof and two-layer counterexample](paper/credit_capacity.pdf) for why equality can fail even with disjoint intervals.

**An exploratory price switch.** In the two excluded pilot questions, higher premiums could prevent premature spending of a small budget, but sometimes prevented all spending. We keep the original fixed-premium comparison. As a separate [sensitivity test](../scripts/audit_eviction_intervals.py) count all reference evictions so far within a question, including those announced at the current visit. Use the high premium while fewer than $L$ victims have been announced or at least half of them belong to the logical roster. Use $64/1024$ otherwise. The high premium is the maximum forecast for an ID never demanded in this question, floored at the low premium. It is $100/1024$ on the calibration data. An exchange then requires a strictly greater drop in predicted risk, so a previously unused ID cannot by itself justify a new displacement. This rule and its comparison to a constant high premium were developed on the pilots after inspecting several price settings and preference rules.

The **hindsight** control uses the true binary next-eight-call outcome instead of the estimated probability. It still makes one decision at a time. It can choose badly between two IDs with the same outcome and need not dominate a causal rule. We also report the savings ceiling above. Neither of these uses new model forwards.

**All columns count [CPU-simulated savings](../benchmarks/results/eviction_intervals.json)** relative to 90,414 misses under the recorded ordinary policy. Fixed and High use $64/1024$ and $100/1024$, respectively. Positive entries mean fewer loads.

| Limit | Packing | Ceiling | Fixed | High | Switch | Hindsight |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,194 | 1,194 | 78 | 122 | 98 | 137 |
| 4 | 3,408 | 3,408 | 328 | 347 | 342 | 786 |
| 16 | 7,568 | 7,568 | 1,205 | 812 | 1,291 | 2,944 |
| 64 | 12,745 | 12,744 | 4,400 | 1,506 | 3,877 | 5,355 |

Of 90,402 reference evictions, 16,085 return within the same request. The ordinary offline gap is 15,927 loads. At a limit of 16, the interval bound reduces this to at most 7,568 attainable savings. Fixed captures 15.9% of this upper bound. Even true eight-call labels with greedy decisions capture only 38.9%. To separate slack in the bound from errors in victim selection, we next solve for actual eviction sequences.

The exploratory switch gains another 86 loads at 16 (40 questions improve, 38 regress). At 64 it loses 523. The high price alone leads the causal variants of this forecast at limits one and four. These reversals argue for keeping the fixed rule as the comparison and reporting each budget separately.

### Which saved loads are actually attainable?

The packing bound counts a saved load as soon as the requested expert is present. In a real cache, another resident may still be missing after that hit. The [schedule constructor](../luckyroute/return_schedule.py) tests whether a set of proposed savings can coexist under the interval limit. It sees the entire reference stream and returns a list of physical victim IDs for every visit. It is an offline comparison.

**Keep every reference hit.** Reserve a subset of the intervals above. A layer with $u$ active reservations needs at least $u$ reference residents missing from our cache, since that many of our slots must hold experts outside the reference. Call each missing resident a hole. A hole must persist until a demand or reference eviction of that ID. A candidate for a new hole cannot be in the current demand. It must not be needed for a reference hit or a reservation before its next reference eviction. If more holes are needed, choose those that will end first.

This greedy construction minimizes the number of open holes at **every cut simultaneously**. At any later cut $r$, the number that will still be open has two lower bounds. Previously opened holes expiring after $r$ must survive. At least $u$ minus the number of possible holes expiring by $r$ must also survive. Taking the earliest expiries achieves the larger of these two numbers for every $r$. The [proof](paper/credit_capacity.pdf) shows how to evict actual weights while realizing all these minima.

**Allow missed hits.** An expert that would have been a reference hit can also be offered as a candidate hole. Charge one unfavorable miss at that visit even if the candidate is never chosen, and credit only the reserved favorable hits. This conservatively computes the suffix excess. Every true schedule appears among the choices of favorable and unfavorable events, so enumerating them would give the exact optimum. We use enumeration only on tiny test instances.

**Check both sides of the bound.** The [unit-limit solver](../luckyroute/unit_displacement.py) is exact even when a lost hit is worthwhile. With one unit of slack only one layer can differ, by at most one missing and one surplus ID. It suffices to track the next demand for the surplus ID and the next demand or eviction for the missing one. When the two caches agree but the suffix excess is already one, they must remain identical. The solver stores an attaining sequence of actual evictions and checks it on both caches.

For any limit we first try inserting reservations in order of increasing end or decreasing start. A reservation stays in the set only if the entire set remains feasible. When the resulting saving matches the packing bound the sequence is optimal.

**Certify the harder cases.** Otherwise the [optional solver](../scripts/solve_savings.py) uses a binary variable for each reservation or permitted loss. The constraints check for enough holes locally and apply the shared bound at every cut. At each cut it suffices to consider a single earlier visit per layer, chosen independently to give the greatest number of holes that must still be open. The suffix with greatest excess is found independently as well. These choices give a violated linear inequality whenever the test fails. See the [derivation and separation algorithm](paper/credit_capacity.pdf).

We release the selected events and a list of weighted inequalities for each such case in the [certificate file](../artifacts/savings_certificate.json). The [checker](../scripts/audit_savings.py) rebuilds the inequalities, takes their weighted sum and bounds the residual objective using each variable's range from zero to one. It includes **all** loss variables even when the numerical search never used them. It performs the upper-bound calculation with integers, replays a legal eviction sequence and requires equality. The one-unit dynamic program supplies a second check at the smallest limit. This method can fail to certify other traces. A fractional relaxation may have a gap.

**Why rounding matters.** The [note](paper/credit_capacity.pdf) gives a five-visit trace with three possible returns. Every pair conflicts, yet half of each return is feasible in the linear relaxation. The fractional optimum is 1.5 and the integer optimum is one. With fresh IDs the gap grows by 0.5 per repetition. After subtracting integer multiples of inequalities, the checker groups the remaining weighted rows by shared variables, including loss permissions. Each component has an integer objective on binary schedules, so it can be rounded down separately. This closes the gap for any number of copies.

**Offline CPU results on measured verifier demands.** Each question starts with its own ordinary occupancy. Ceiling is the smaller of the interval and ordinary offline bounds per question. Forward tries reservations by end time. Either takes the better of both insertion orders. Optimum is the exact net saving. Gap is the excess of Ceiling over Optimum. Loose counts questions with a positive gap. Dual counts questions needing an additional upper certificate because both insertions fell short of the packing bound. The [report](../benchmarks/results/savings_summary.json) includes one digest per eviction sequence.

| Reference sample | Limit | Ceiling | Forward | Either | Optimum | Gap | Loose | Dual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Protection | 1 | 1,194 | 1,168 | 1,182 | 1,183 | 11 | 10 | 10 |
| Protection | 4 | 3,408 | 3,373 | 3,377 | 3,377 | 31 | 20 | 20 |
| Protection | 16 | 7,568 | 7,536 | 7,539 | 7,540 | 28 | 18 | 18 |
| Protection | 64 | 12,744 | 12,648 | 12,672 | 12,675 | 69 | 20 | 21 |
| Forecast | 1 | 791 | 780 | 785 | 786 | 5 | 4 | 5 |
| Forecast | 4 | 2,317 | 2,288 | 2,303 | 2,305 | 12 | 10 | 11 |
| Forecast | 16 | 5,175 | 5,146 | 5,146 | 5,147 | 28 | 16 | 16 |
| Forecast | 64 | 8,783 | 8,735 | 8,754 | 8,758 | 25 | 10 | 12 |

All 672 question–limit pairs have matching lower and upper bounds. For 113 of them we used additional inequalities. In every case there is an optimum preserving all reference hits. We did not assume this during certification. Across all eight rows, taking the better insertion order for each question falls short by just 13 loads in total. This is an offline construction with access to future demands.

At a limit of 16 the two optima save 7,540 of 90,414 and 5,147 of 66,603 loads. The original causal forecast with this guard captures 16.0% and 17.3% of these savings. The packing bound overstates the optimum by 28 loads on each sample. The much larger loss occurs when the controller has to pick victims without knowing the future. The ranking without a reference cache used below has no such limit. It may also change the starting state and demand sequence.

### Does the forecast survive a change in starting state?

The 96 ordinary traces used above suggest replacing experts by predicted demand without maintaining a reference cache. This is a hypothesis formed after observing a replay. We test it on [72 other questions](../artifacts/forecast_serving_plan.json). No entry in the table is fitted on either sample. The [new study](../scripts/bench_forecast_serving.py) reserves two more questions for a compatibility check.

Use the same committed list of up to 48 cold experts for routing throughout. During verification, choose victims in one of three ways.

- **Ordinary** delegates to the existing loader.
- **Roster** evicts outside the logical roster first.
- **Forecast** evicts in ascending order of predicted probability of reuse.

The last two break ties by least recent use in this question and then smaller ID. Both fill free slots first. Neither assumes that a credited expert still occupies a slot. The [adapter](../luckyroute/forecast_runtime.py) gives the original loader one eligible victim at a time to preserve its internal accounting. This can add substantial CPU work. The original policy remains active outside verification, including prefill. A new request clears the history of verifier demands and keeps the physical cache.

Run each group of six questions in a separate process per policy. Every process uses the same initial file and excludes one warm-up. The six policy orders occur twice each. The primary outcome subtracts Ordinary from Forecast in total verifier misses including rejected work. Hold Roster's position fixed in each group and permute the other labels while preserving the six order counts. Under the sharp null of no current or later effect of this swap, compare the absolute difference to all 216 assignments. Count all questions, even if their answers change.

The [auditor](../scripts/summarize_forecast_serving.py) independently sorts the eligible IDs for every Roster and Forecast eviction, checks victim order and counts, then splits the observed difference into three terms in this order.

1. Keep the ordinary arm's demands and post-prefill contents. Simulate the other ranking.
2. Substitute the other arm's post-prefill contents, still replaying ordinary demands.
3. Substitute the other arm's complete demand sequence. This must reproduce its recorded miss count.

The first two comparisons are CPU simulations. Their contributions depend on the order in which we change the inputs. The difference between whole-request misses and verifier misses includes prefill. This separate count tests whether the system moved work outside the measured verifier.

| Live replacement | Correct | Calls | Lookups | Misses | Other misses | Whole request |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 69 | 3,029 | 1,913,974 | 66,603 | 139,676 | 206,279 |
| Roster | 69 | 3,017 | 1,913,041 | 56,031 | 141,625 | 197,656 |
| Forecast | 69 | 3,017 | 1,913,308 | 54,109 | 139,892 | 194,001 |

| Change from Ordinary | Ranking | Entry | Demand | Verifier | Other | Whole | Fewer | More |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Roster | -8,082 | -2,564 | 74 | -10,572 | 1,949 | -8,623 | 68 | 4 |
| Forecast | -9,372 | -3,223 | 101 | -12,494 | 216 | -12,278 | 71 | 1 |

**Measured verifier misses.** Forecast avoided 12,494 misses (18.8%). It had fewer on 71 of 72 questions and in all twelve groups. Only two of 216 conditional assignments gave at least this large an absolute difference. Leaving out any single group preserved between 11,119 and 11,773 fewer misses. All three rules agreed on all 72 visible response hashes and retained route sequences, including the three completions stopped at the length cap. Forecast and Ordinary agreed on all call boundaries and selected IDs in only 60 questions. Equal outputs did not imply equal work.

**What changed.** The last two columns of the second table count questions with fewer and more verifier misses. The first three are differences from the CPU reconstruction. Changing only the ranking on the ordinary trace explains 9,372 fewer misses. Replacing the post-prefill cache as well saves another 3,223. Substituting the measured demands adds back 101. The two arms never began verification with identical physical sets on all layers. Even the first scored prompt follows an arm-specific warmup.

**Whole requests.** Other misses rose by 216, leaving a net reduction of 12,278 (6.0%). The totals conceal a reversal. Pooling the first two positions in each group after seeing the data gives 9,168 fewer verifier misses and 15,379 fewer engine misses. The last four positions still save 3,326 verifier misses but **add 3,101 engine misses**. A miss is a load counted by the engine. File caching, overlapping transfers and host work can all change its cost.

### Does reducing verifier misses shorten a request?

Timing requires a separate measurement. The instrumented loader copies its slot state, checks each replacement and writes an event for each layer. In the [timing implementation](../luckyroute/ranked_runtime.py) the loader instead supplies the IDs it already has in host memory. Each arm records one digest of the ordered IDs per cycle, the proposed and committed widths and three counts. We retain the engine's normal replacement path to keep the metadata used by later prompt processing consistent.

After $t$ completed verifier invocations, write $s_e$ for the nonnegative integer prediction and $r_e\in[0,t]$ for the last invocation that requested expert $e$. An unseen expert has $r_e=0$. For $E$ experts numbered from zero, the key

$$K_e = E\big((t+1)s_e+r_e\big)+e$$

orders candidates by prediction, then recency, then expert ID. Each field fits in the radix used by the preceding field. For Roster the prediction is the membership bit. Compute the keys only on a call with an eviction and reuse them across its misses. Update the history once per call, including discarded inputs, since the loader had to bring their experts into memory. This history is separate from the list of routing credits, which advances only on accepted inputs. Reset both histories for the next question while keeping the physical cache.

The [CPU check](../scripts/audit_rank_equivalence.py) reconstructs the slot sets from the first occupancy and the actual requests in the instrumented study. It uses the packed keys to predict each forced eviction in order. A wrong tie, an extra eviction and a missing load each fail the check.

We fixed the [timing plan](../artifacts/ranked_serving_plan.json) before collecting the 72-question instrumented sample. Another 216 questions form twelve groups of eighteen. Two more test the interface. We use all six orders twice, a fresh process for every arm and the same routing rule for the three eviction policies. The primary endpoint is the difference in total request milliseconds between Forecast and Ordinary. We include every assigned question, even if its output or correctness changes, and exclude startup, warm-up and teardown. We use the same conditional permutation test as for the instrumented study, now on group time differences. Secondary analyses include serving order, task rate, change in requests outside verification and sensitivity to an increase of at least 1,024 MB in system swap usage between the two endpoint readings of any process in the group. The last analysis omits the entire group and has no bearing on the primary test.

The shorter, instrumented study suggested that total traffic savings
could be concentrated in the first two questions per process. Before
scoring any of the 216 timing questions we fixed a descriptive split.
Within each group of 18 after warmup we compare positions 1–2 with 3–18,
preserving arrival order within each arm. We report Forecast minus
Ordinary for summed request milliseconds, time to first token, verifier
misses and engine misses. Give totals and per-question differences
in each segment and the full sample. Check sensitivity by omitting each
of the 12 groups in turn. Include failures and high-swap groups. Exclude
the pilot. The primary comparison, allocation, timing and swap
sensitivity specified by the original plan remain unchanged. There
is no separate significance test or claim that later requests reach
steady state.

## Timed Serving Results

Live GPU timing measured whole requests in a separate sample of 216 tasks across 12 groups using 6 orders twice with a fresh process per policy within each group. Hardware instrumentation recorded aggregate counters without a per-event trace. All groups remained in the swap sensitivity check with zero omitted groups. Sources include [ranked summary](../benchmarks/results/ranked_summary.json) and [timing plan](../artifacts/ranked_serving_plan.json).

| Timed policy | Correct | Cut | Seconds | TTFT (s) | Request p95 (s) | Decode (tok/s) | Client (tok/s) | Correct/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 201 | 9 | 2,708.2 | 6.54 | 22.82 | 26.87 | 12.22 | 4.453 |
| Roster | 201 | 9 | 2,695.2 | 6.78 | 21.06 | 27.84 | 12.28 | 4.475 |
| Forecast | 201 | 9 | 2,666.1 | 6.65 | 21.15 | 28.00 | 12.41 | 4.524 |

| Timed policy | Calls | Verifier lookups | Evictions | Verifier misses | Other misses | Whole request misses |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 10,197 | 6,258,770 | 150,806 | 150,817 | 389,354 | 540,171 |
| Roster | 10,183 | 6,256,234 | 137,484 | 137,495 | 406,695 | 544,190 |
| Forecast | 10,183 | 6,256,155 | 132,413 | 132,424 | 406,089 | 538,513 |

## Statistical Contrasts and Limits

Forecast cuts 12.2% of verifier misses relative to Ordinary (18,393 fewer misses) and 0.31% of whole-request misses (1,658 fewer misses). Total request time ratio is 0.9844 with a paired group bootstrap 95% interval of [0.9657, 1.0035] and a Forecast minus Ordinary difference of -42,160 ms. Primary conditional randomization on Roster slots and order counts under the sharp null of no direct or carryover effect yields two-sided p = 0.2222 (48 of 216 assignments as extreme). Secondary correct-per-minute difference is 0.0704 with two-sided p = 0.2222.

All three policies record 201 correct completions and 9 length-capped outputs. Response hashes match across 216 of 216 tasks. Forecast and Ordinary match on 202 of 216 route checksums. Among the 14 items with differing route digests, 11 of the 14 were the first scored request of their group, 2 the second, and one later after warmup. Because the digest includes call widths and retained counts, it cannot show whether retained IDs changed. In the post-hoc [digest audit](../benchmarks/results/ranked_identity.json), engine-miss differences sum to -10,604 across those 14 items and +8,946 across the 202 matching items. Conditioning on observed outcomes is post hoc and does not identify causal effects. Descriptive TTFT places Ordinary at 6.54 s, Forecast at 6.65 s, and Roster at 6.78 s, and Roster remains a separate control arm. No SSD byte transfer claim is made. A postcollection fix updated the arrival-order script after the original pass inspected compact score rows without counters and failed; the revised script reads the same fields after validating raw records, leaving the pre-specified positional split and formulas unchanged.

## Positional Split Within Fresh Processes

Within each group of 18 tasks after warmup, arrival indices 1–2 (24 tasks) and 3–18 (192 tasks) preserve order across 12 groups and 6 orders twice. See [ranked summary](../benchmarks/results/ranked_summary.json) and [position records](../benchmarks/results/rank_positions.json). In the table below, Count is task count, Time (ms) and Mean (ms) report Forecast minus Ordinary total and per-task wall time, Mean TTFT (ms) reports Forecast minus Ordinary mean time to first token, Verifier and Whole report Forecast minus Ordinary miss counts, and Omit min and Omit max report leave-one-group-out total time deltas in milliseconds.

| Position | Count | Time (ms) | Mean (ms) | Mean TTFT (ms) | Verifier | Whole | Omit min (ms) | Omit max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–2 | 24 | -45,666 | -1902.8 | -640.2 | -10,248 | -15,979 | -46,371 | -37,350 |
| 3–18 | 192 | 3,506 | 18.3 | 207.2 | -8,145 | 14,321 | -9,551 | 16,494 |
| All | 216 | -42,160 | -195.2 | 113.0 | -18,393 | -1,658 | -55,922 | -24,435 |

## Position Effects and Limits

Arrival indices 1–2 save 45,666 ms and cut whole-request misses by 15,979 alongside 10,248 fewer verifier misses. Arrival indices 3–18 add 3,506 ms and 14,321 whole-request misses despite 8,145 fewer verifier misses. Early gains do not persist across later requests in the same worker, so these figures do not support long-run inference.

## Does switching back after two requests help? (prospective design, no observations yet)

A frozen follow-up on DeepSeek-V4.1 plans an opt-in startup-window verifier replacement policy for an earlier ranked-serving study design targeting wall-clock savings in the first two scored requests after warmup and higher whole-request misses later. Switching rules alters downstream physical cache state, so summing or recombining separate policy times cannot predict a switch. All arms keep identical committed-eight credit routing and verifier-only replacement.

The study uses 220 held-aside GSM8K training-split items, comprising 216 scored items across 12 groups of 18 tasks and 4 pilot items, with no test-split generalization. Each group runs one worker per arm in six counterbalanced orders twice, each with its own warmup. Forecast applies the ranked rule to every request. Ordinary applies the baseline rule to every request. Startup applies Forecast through warmup (index 0) and the first two scored requests (indices 1 and 2), then switches to Ordinary for all later requests in the same worker while retaining prior physical state, with no manual cache flush or model edits.

Runtime instrumentation records one-byte markers (F or P) at the first verification cycle after commit, validated inclusive of warmup and invariant within each request rather than inferred from the requested arm. The primary estimand is signed total request time in milliseconds of Startup minus Ordinary over all 216 scored requests, including errors and truncations while excluding startup, warmup, and teardown. The secondary planned comparison is Startup minus Forecast. Under the sharp null of no direct or carryover effect, two-sided conditional randomization tests fix order counts with Holm adjustment across both contrasts. The Startup versus Ordinary test fixes the positions of Forecast across arms, while the Startup versus Forecast test fixes the positions of Ordinary across arms. Secondary counts, TTFT, correctness, order, splits, swap sensitivity, and route or digest tallies remain descriptive, linked via [startup plan](../artifacts/startup_plan.json). Fresh service comparisons on the prior runtime are blocked.

### Price the time a resident stays displaced

A forecast error can keep part of the budget unavailable long after a single decision. Consider a **hole**, a reference resident that we no longer hold. It matters how soon the reference evicts that ID. Earlier work such as [EVA](https://www.cs.cmu.edu/~beckmann/publications/papers/2017.hpca.eva.pdf) charges for the time a line uses the cache. Here we charge for the time a *missing* expert uses part of the allowed discrepancy with a specified reference.

**Exact accounting.** A new hole begins when our eviction removes an expert that remains in the reference. It ends at the next demand or reference eviction of that expert in that layer, whichever comes first. A demand brings the expert into both caches. A reference eviction removes it from both. Between those events the reference must keep it and our demand-only cache cannot bring it back. Thus both the lifetime and the type of termination are fixed once the hole is opened on a given reference stream. A demand ending a hole costs one unfavorable miss. Every unfavorable miss ends such a hole.

There is one visit per layer in a verifier call. Count the holes after each complete call. Their sum is the sum of the lengths of all hole intervals, counting the call that opened each hole, excluding its closing call, and stopping at the end of the question. This identity is exact even if a single ID leaves and returns repeatedly. We check it for every policy and request in [replay](../scripts/replay_eviction_duration.py). The every-interval limit still applies after each layer visit.

**Prices.** Use the same eight-call horizon. For a candidate outside the updated reference, estimate its chance of being requested again by the horizon. For one inside, estimate its chance of being requested by then **before** a reference eviction. Add $1/16$ times the expected fraction of those eight calls occupied by the new hole. Include the current call in the occupancy fraction. End every exposure at the request boundary. The model has no advance knowledge of the stopping time. These prices are a one-step objective. In particular, an outside candidate might be evicted again before its predicted return.

We fit the [tables](../artifacts/eviction_duration.json) on the ordinary arm of the 96-question protection experiment. We evaluate them only on the ordinary arm of the 72-question forecast experiment. Split the earlier 560 cells into three classes by the reference decision for the current layer. An expert can stay absent, be evicted now or remain resident. Exclude demanded experts. Fit each probability and the expected occupancy fraction with the same smoothing and rounding as the original predictor. At a tie, prefer evicting outside the reference. No next-layer or later-call decision is visible when making a choice.

**Comparison at a shared limit of 16.** Original uses the eight calibration prompts. Pooled refits the same predictor on the 96 questions. Status uses the three classes above. Competing also distinguishes an adverse return from a return after reference eviction. These four rules add a fixed premium of $1/16$ inside the reference. Duration uses the expected occupancy charge instead. Free removes the premium from Competing. The primary comparison subtracts Status from Duration in total simulated loads. Competing isolates the incremental contribution of the time charge. A negative difference favors the new rule.

| Simulated price | Misses | Saved | Favorable | Unfavorable | Opened | Area | Worst excess |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 65,710 | 893 | 914 | 21 | 1,777 | 47,145 | 2 |
| Pooled | 65,689 | 914 | 932 | 18 | 1,778 | 47,178 | 2 |
| Status | 65,753 | 850 | 867 | 17 | 1,756 | 47,085 | 1 |
| Competing | 65,753 | 850 | 867 | 17 | 1,756 | 47,087 | 1 |
| Duration | 65,753 | 850 | 867 | 17 | 1,756 | 47,088 | 1 |
| Free | 65,954 | 649 | 678 | 29 | 2,028 | 48,205 | 2 |

Duration tied Status in misses on each of the 72 questions. Even the aggregate occupancy changed by just three hole-calls. Charging nothing cost 201 additional loads relative to Duration, and the simpler Pooled predictor saved 64 more loads than Duration. On this sample, refining the prediction of when a hole closes did little to improve the choice of victims.

### Reserve opportunities for other layers

A shared limit lets one layer spend the entire allowance before a more valuable opportunity arises in another. Can a fixed list of local limits improve a causal policy **without changing the forecast**?

**Fit the limits.** Let $G_i(q)$ be the sum of the per-question packing counts $K_i(q)$ for layer $i$ in the 96 training traces. The [allocator](../luckyroute/layer_quota.py) chooses nonnegative integer $q_i$ to maximize $\sum_i G_i(q_i)$ given $\sum_i q_i=16$. Each additional unit has nonincreasing marginal value. A min-cost flow represents the packing with one unit of flow per available slot, timeline edges of zero cost and a unit-capacity edge of cost $-1$ for each return interval. The flow value function is convex in the number of units and has integral optima at integral supplies. Negating and summing gives the claimed concavity. Taking the largest marginal gains is exact for this proxy. Ties favor earlier layers, then smaller depths. The allocation has no optimality guarantee for the actual demand sequence.

**Use the limits.** Let $h_i$ count missing reference residents in this layer. A visit can close existing holes before opening new ones. If $z_i$ remain, at most $q_i-z_i$ additional residents may be displaced. Keep that many of the cheapest eligible residents in the victim list, using the same ordering as the forecast. Exclude the rest. The reference fallback always exists since the visit can avoid opening any holes. The global check $s+\sum_i h_i\le16$ still applies after every layer visit.

**Compare six rules on the separate 72 questions.** All use the original eight-prompt forecast and the same premium of $1/16$. Shared uses only the global check. Tail gives one local slot to each of the last sixteen layers. Split uses $s_i+h_i\le q_i$ separately in each layer, where $s_i$ is that layer's maximum suffix excess. This implies the global check since $s\le\sum_i s_i$. Pool uses the same local caps on holes but shares the excess. Extra adds one local slot to each layer with positive $q_i$. Wide reoptimizes the packing objective with the same total local allowance as Extra. In these last two cases the local limits can sum to more than sixteen. The shared guard still prevents simultaneous use of more than sixteen units.

**Development and comparison.** On the first 64 training questions we fit candidate allocations. The last 32 helped select Extra. We explored splitting and pooling, different total local allowances and variations of the premium. Earlier exploratory work also examined alternative rankings and duration predictions on these training data. We refit the [limits](../artifacts/layer_quota.json) on all 96 questions. The comparison selected before collecting the test traces is Extra minus Shared in total verifier misses. The [replay](../scripts/replay_layer_quota.py) checks both constraints after each visit and includes rejected inputs. Negative changes favor the candidate.

**Offline CPU replay of causal rules.** Saved counts loads avoided relative to ordinary replacement. The last three columns compare misses with Shared, giving total change and counts of questions with fewer or more misses. [Per-question results](../benchmarks/results/layer_quota_summary.json) include both sides of every comparison.

| Layer limits | Saved | Favorable | Unfavorable | Opened | Area | Worst excess | Change | Fewer | More |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared | 893 | 914 | 21 | 1,777 | 47,145 | 2 | 0 | 0 | 0 |
| Tail | 879 | 943 | 64 | 1,864 | 36,418 | 4 | 14 | 21 | 48 |
| Split | 972 | 1,061 | 89 | 1,999 | 35,141 | 4 | -79 | 24 | 41 |
| Pool | 968 | 1,081 | 113 | 2,109 | 36,306 | 4 | -75 | 23 | 41 |
| Wide | 1,006 | 1,058 | 52 | 1,989 | 45,458 | 3 | -113 | 40 | 24 |
| Extra | 979 | 1,062 | 83 | 2,261 | 43,558 | 4 | -86 | 34 | 29 |

Extra allocates 30 local units across 14 of the 40 layers. It avoids 86 more loads than Shared. The saving ranges from 58 to 91 after dropping one group. It comes from 148 additional favorable hits at the expense of 62 additional misses on reference hits. The worst excess rises from two to four. Pool and Split also save more in aggregate than Shared, yet each makes 41 of the 72 questions worse.

Wide saves 113 more loads than Shared and adds 31 unfavorable misses. It reduces total misses in eleven groups and ties in one. This was a secondary comparison. Even Wide captures only 19.5% of the certified optimum of 5,147. The table supports testing how layers share a limit. It gives no timing advantage for enforcement inside a server.

### Do calibrated forecast adjustments and per-layer quotas improve causal eviction?

This control tests whether co-occurrence pair adjustments and per-layer quotas improve cache savings over Shared and Wide scored references without raising adverse misses. CPU replay only, using [procedures](../scripts/replay_eviction_controls.py) and [per-question results](../benchmarks/results/eviction_controls.json), with no wall-clock latency or throughput claims.

Pair estimates whether an absent expert $e$ returns within the next 8 same-layer visits of the same prompt across 8 calibration streams, using base rate $p = (\text{returns}+1)/(\text{exposures}+32)$. For each current requested expert, Pair computes an empirical estimate $q$ conditional on that ID shrunk toward $p$ using 64 pseudo-exposures, clips $z = \text{clip}(256(q-p), -64, 64)$, rounds each $z$, averages across current experts, rounds the average, adds it to the integer score, and clips the final score to $[0, 1024]$. Prior replaces pair terms with $256(p - \bar{p}_{\ell})$ clipped to $[-64, 64]$, rounded, added to the integer score, and separately clipped to $[0, 1024]$, where $\bar{p}_{\ell}$ is the layer mean. Shuffled pair permutes conditioning IDs within each layer, and Shuffled prior permutes expert IDs.

Calibration uses the 8 streams above, while evaluation is separate. Realized and Cautious fit per-layer quotas on 96 training requests via single-layer curves for $q \in [0, 16]$ and dynamic programming maximizing net savings or net savings minus adverse misses, bounding quota sums at 30 under a global guard of 16. Adverse counts individual expert misses on the controller despite an Ordinary hit at the same layer visit, not question count. Worst is the maximum cumulative excess misses over Ordinary on any contiguous visit interval within one request, or zero. Realized saves 4 more than Wide on 72 but 21 fewer on 21. Pair added to Wide gains 28 on 72 but loses 17 on 21 and reaches worst excess 6. Prior sits below Shared on 72 and above Shared on 21. Unshuffled Pair beats Shuffled pair on both sets, and no control replaces Wide.

| Eviction control | Saved on 72 | Adverse on 72 | Worst on 72 | Saved on 21 | Adverse on 21 | Worst on 21 |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 893 | 21 | 2 | 292 | 10 | 1 |
| Pair | 901 | 24 | 2 | 300 | 9 | 2 |
| Shuffled pair | 887 | 26 | 2 | 290 | 11 | 1 |
| Prior | 834 | 55 | 2 | 301 | 11 | 2 |
| Shuffled prior | 690 | 59 | 4 | 232 | 18 | 2 |
| Wide | 1,006 | 52 | 3 | 348 | 10 | 1 |
| Pair on Wide | 1,034 | 53 | 6 | 331 | 12 | 2 |
| Shuffled on Wide | 1,016 | 55 | 3 | 321 | 17 | 1 |
| Realized | 1,010 | 52 | 3 | 327 | 10 | 2 |
| Cautious | 1,003 | 39 | 2 | 316 | 9 | 2 |

### Does the loader already know which residents will leave?

The most useful missing resident can be one that the reference is about to evict. Such a displacement can close without a load and quickly free a unit of the interval limit. Observing the reference's priorities is a way to test this idea without fitting another predictor.

**A conditional guarantee.** Consider a reference survivor ranked $r$ from the front of a victim queue. Suppose it is never demanded before $r$ subsequent evictions in its layer. Suppose also that every earlier eviction removes someone ahead of it and no one moves ahead of it in the meantime. The resident then leaves by the $r$th eviction. The proof counts the at most $r-1$ IDs ahead of it. Real loaders can change order, protect a demanded ID or alter admission mode. The interval guard therefore charges a full unit for the missing resident even when $r=1$.

**Separate measurement and simulation.** The [plan](../artifacts/victim_order_plan.json) takes the remaining 23 GSM8K questions from indices 256–1318 after excluding the earlier numeric, scheduling, protection, forecast and timing studies and their pilots. Two questions test compatibility. Three groups of seven start independent processes, each with one excluded warmup. Only the ordinary policy runs in the server. At each layer, after serving the demand, the [observer](../luckyroute/victim_order.py) records the four lowest-priority residents outside that demand. It uses the loader's current short or dual frequency score. In dual mode with a full probationary set, it sorts that set first, as for an incoming ID with one hit. Ties use recency and ID. No future admission or demand enters this list.

**Replay the same requests.** All price rules use the same eight-call demand forecast and the shared limit of 16. Each sees the reference victims and ranking at the current layer before choosing its own victims. Fixed charges an extra $64/1024$ to displace any remaining reference resident. Discount charges $0,16,32,48$ in units of $1/1024$ for the four ranks in order. Other survivors still cost 64 extra. Reverse gives those four the same discounts in reverse order. Head waives the charge for the first candidate only. Free waives every charge. A reference survivor already absent from the candidate cache keeps its place in the order. We still pay the full cost for every load and every outstanding displacement.

We compare Discount with Fixed in total verifier loads. The other comparisons are exploratory. The [CPU checker](../scripts/summarize_victim_order.py) verifies the original counters, slot contents, rank eligibility and each policy's hole lifetimes. This experiment cannot establish how an alternative replacement policy would affect prefill, later questions or throughput.

## Priority-rule replay results

| Priority rule | Saved | Favorable | Adverse | Opened | Released | Within two | Remaining | Area | Worst excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 292 | 302 | 10 | 534 | 188 | 15 | 336 | 16,040 | 1 |
| Discount | 280 | 305 | 25 | 2,264 | 1,909 | 993 | 330 | 16,160 | 2 |
| Reverse | 274 | 298 | 24 | 1,247 | 889 | 147 | 334 | 16,206 | 2 |
| Head | 286 | 303 | 17 | 1,598 | 1,249 | 661 | 332 | 16,201 | 2 |
| Free | 252 | 267 | 15 | 741 | 394 | 55 | 332 | 16,398 | 2 |

## Observations and definitions

All comparisons evaluate CPU replays on the exact same captured DeepSeek-V4.1 ordinary reference trajectory across 21 GSM8K test questions (3 groups of 7, 1,033 verifier calls, 40 layers per call, 20,179 reference verifier misses). Flag counts record 35,972 short visits and 5,348 dual visits with probation first. Only Ordinary was observed live in this sample, with no deployed proof about time, routing, bytes, or generalization. Fixed and Discount yield identical counts in both reports. In the rank study, Discount minus Fixed equals +12 misses (6 questions improve, 13 worse, 2 ties), Head equals +6, Reverse equals +18, and Free equals +40.

Area equals the sum of open holes at the ends of verifier calls. Within two counts holes released by reference eviction within two calls without intervening demand. The first technical pilot failed because layer lookup used a table replaced by a native miss. The observer now holds the old table for layer lookup and then samples post-load priorities from the bank. The pilot rerun completed before the main replay with no price, question, or split change. See [victim order summary](../benchmarks/results/victim_order_summary.json).

## Occupancy-rent displacement pricing

Fixed-trace CPU replay of an expert cache evaluates candidate evictions against a shared cross-layer hole limit. A hole denotes a reference resident missing from the simulated cache. It consumes one unit of a shared limit until demanded or evicted by the reference. Across layers, $L = 16$ caps the hole budget. The base displacement premium is 64 on a forecast scale of 1,024. Scores $q_i$ are heuristic integer forecasts on this scale. Pressure $P$ equals the updated worst nonnegative suffix excess plus remaining old holes after the current demand and reference evictions, before any new holes. The interval bound of 16 applies to excess cache misses on each contiguous interval. The guard checks suffix excess plus holes. For $L = 0$, no holes are permitted.

Each step takes four observed true survivors in reference order. It compresses them by keeping entries that still belong to the simulated cache. Retained entries receive ranks starting at 1. Each candidate inside these four receives $d = r + g$, where $r$ is its compressed rank and $g$ counts absent IDs among the four. Outside those four, $r = 5$ applies, so $d = 5 + g$. Estimated lifetime is $h = \min(16, \lceil d \cdot n / v \rceil)$ for $n$ prior visits and $v$ prior reference evictions in the layer. When $v = 0$, $h = d$. Occupancy instead fixes $h = 2$. Lifetime adds $\lfloor 64 P h / (16 L) \rfloor$ to 64.

$$\text{cost}_{\text{in}}(i) = q_i + 64 + \left\lfloor \frac{64 P h_i}{16 L} \right\rfloor, \qquad \text{cost}_{\text{out}}(i) = q_i$$

To select $m$ victims given remaining room $L - P$, the exact single-step minimum derives from sorted costs inside and outside. Here $m$ denotes the number of slots needed to restore capacity, and feasible targets have size at most the layer capacity. There are always at least $m$ eligible outside candidates because $|A \cup \text{demand}| = \text{capacity} + m$ for $m > 0$ and the target includes demand with size at most capacity. Choosing outside candidates alone is therefore feasible, and outside victims serve as a support fallback when $m$ exceeds the number of eligible inside candidates or when no strictly cheaper inside replacement exists. Let $a_j$ be increasing costs inside survivors and $b_j$ be increasing costs outside. For a given $j$, only the cheapest subsets matter. The marginal change is $a_j - b_{m - j + 1}$. This difference is nondecreasing. Take negative increments within $0 \le j \le \min(m, L - P, \text{number inside})$. Break ties by fewer holes, older last demand, and lower identifier.

Local optimality is not global. In a capacity-five cache initially holding 0..4, demanding 5 while the reference evicts 0 under scores $q_0 = 200$, $q_1 = 100$, and other items 300 with room at $P = 0$ compares $100 + 64 < 200$. It evicts 1 and incurs an extra miss when 1 is later demanded. Pre-data evaluation centers on total simulated verifier misses for Lifetime minus Fixed (64) across the same 21 questions. Secondary checks cover Occupancy, Discount, and Wide (sum 30 across local limits still sharing 16, unchanged flat price, no need for rank, using original frozen quotas). See [policy](../luckyroute/rent_guard.py) and [CPU replay](../scripts/replay_rent.py).

## Occupancy-rent replay results

| Displacement price | Misses | Change | Fewer | More | Tied | Favorable | Adverse | Area | Worst excess |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 19,887 | 0 | 0 | 0 | 21 | 302 | 10 | 16,040 | 1 |
| Discount | 19,899 | 12 | 6 | 13 | 2 | 305 | 25 | 16,160 | 2 |
| Occupancy | 19,887 | 0 | 0 | 0 | 21 | 302 | 10 | 16,039 | 1 |
| Lifetime | 19,868 | -19 | 11 | 8 | 2 | 336 | 25 | 14,946 | 2 |
| Wide | 19,831 | -56 | 14 | 7 | 0 | 358 | 10 | 15,622 | 1 |

The table shows CPU replay of the same 21 GSM8K test questions on DeepSeek-V4.1. Lifetime trades +34 favorable replacements against +15 adverse replacements relative to Fixed, while Wide is stronger on these traces with +56 favorable replacements and no added adverse replacements versus Fixed. See [rent summary](../benchmarks/results/rent_summary.json).

### How much must a cache reload after a rejection?

A different design makes the logical roster follow **committed** accesses. Suppose every tentative update can admit only IDs requested at that position. Consider one layer with $C$ physical slots, an entry cache $R$ and a logical set $H_0$ of $C-s$ IDs. We can either reserve $s$ slots outside that set or allow up to $B$ members of the logical set to be missing. These are distinct controls. At call entry $|H_0\setminus R|\le B$. The physical slots stay full throughout.

Row $j$ demands $D_j$. All $D=\bigcup_{j=1}^b D_j$ must fit at the same instant. We know the tentative logical successors $H_1,\ldots,H_b$ before learning how many inputs $m\ge1$ survive. Each successor has $C-s$ entries and satisfies

$$
D_j\subseteq H_j\subseteq H_{j-1}\cup D_j.
$$

There is no staging outside the physical slots. The server must end with at most $B$ missing members of $H_m$. The [reservation algorithm](../luckyroute/cache_restore.py) achieves the **minimum possible number of post-verification reads simultaneously for every accepted length** at this call.

1. Admit all mandatory misses $D\setminus R$. Fill the remaining slots from $R\setminus D$, prioritizing entries required for the largest number of tentative prefixes.
2. After learning $m$, reload just enough missing members of $H_m$ to restore the tolerance. Keep all members already present. The implementation breaks remaining ties by smaller ID.

**Proof.** The sets $H_j\setminus D$ shrink by inclusion. Their intersections with $R$ are therefore prefixes of the same priority order. Every possible $m$ gets as many of those residents as can fit next to $D$. Let $r_m=(|D\cup H_m|-C)_+$. Immediately after computation the number missing from $H_m$ is

$$
\max\bigl\{|H_m\setminus(R\cup D)|,\ r_m\bigr\}.
$$

The first term is at most $B$ by the entry condition and nesting. The second term is unavoidable for *any* compute placement because it has to contain $D$. The required refills are exactly $(r_m-B)_+$. A clairvoyant policy given $m$ cannot improve this count for that call. With LRU, ordering the non-demand residents by recency suffices. No claim is made about minimizing total future reads.

The worst case is $m=1$. If each of at most $w$ rows selects $k$ IDs, $r_1\le ((w-1)k-s)_+$ because the anchor's IDs belong to $H_1$. Thus $s+B\ge(w-1)k$ eliminates immediate repairs. With enough distinct experts the bound is tight. Let the anchor hit and all remaining rows ask for disjoint sets outside $H_1$. At width eight and six experts per row the worst case costs 42 slots per layer. Deferred reads can still surface on subsequent calls.

**Across calls.** Write $p=|H_0\setminus R|$, $p'$ for the final deficit, $q=|D\setminus H_0|$ and $a$ for all actual reads, including repairs. If $f$ of the $p$ missing logical entries are requested, the mandatory reads are at most $q+f$ and $|H_m\setminus(R\cup D)|\le p-f$. Hence

$$
a+p'\le q+p+r_m\le 2q+p.
$$

The last inequality follows from $H_m\setminus D\subseteq H_0\setminus D$. On any interval total reads are at most twice the logical cold count plus the initial deficit, at most $B$. The factor two can be attained asymptotically. With two logical and two physical slots, alternate hot anchors and two different cold drafts. Retain only each anchor. With $B=1$ the next anchor can always be the displaced hot expert. With $B=0$ that expert must be restored immediately. [Small exhaustive cases](../tests/test_cache_restore.py) also compare the common placement to the best placement separately for each outcome.

**Choosing the slack.** By the [LRU stack property](https://doi.org/10.1147/sj.92.0078), for fixed selected lists the top $C-s$ entries of one recency order give every candidate $H_m$. A prefix count of $D$ in that order yields all $r_m$ values. The [replay](../scripts/replay_cache_restore.py) uses the allocation solver to minimize the sum of repair reads at fixed model-wide slack. It fits on seven prompts and evaluates on the omitted eighth, separately per trajectory and for each kind of slack. All admissions are simulated. The observed gates and accepted lengths remain fixed. Changing the logical set in a live router could also change those inputs.

**How much room to leave.** In the [CPU replay](../benchmarks/results/cache_restore.json) of the ordinary Carry trajectory, the full 7,040 slots serve the same frozen lists in every row below. Reserving $s$ per layer shortens the logical roster to $C-s$. Tolerating $B$ missing IDs instead keeps the full logical roster. “Logical cold” counts demanded IDs outside that roster on entry. A logical miss can hit a physical slot. “Missing hits” counts demands for logical members that were absent from memory, already included in demand reads.

| Reserved $s$ | Tolerance $B$ | Logical cold | Missing hits | Demand reads | Repairs | Total reads | Max repairs in one call |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 13,286 | 0 | 13,286 | 2,398 | 15,684 | 99 |
| 1 | 0 | 13,584 | 0 | 12,572 | 561 | 13,133 | 67 |
| 4 | 0 | 14,590 | 0 | 12,314 | 33 | 12,347 | 16 |
| 6 | 0 | 15,188 | 0 | 12,254 | 13 | 12,267 | 11 |
| 42 | 0 | 28,292 | 0 | 12,744 | 0 | 12,744 | 0 |
| 0 | 1 | 13,286 | 37 | 12,584 | 545 | 13,129 | 67 |
| 0 | 4 | 13,286 | 53 | 12,360 | 27 | 12,387 | 13 |
| 0 | 6 | 13,286 | 54 | 12,352 | 9 | 12,361 | 8 |
| 0 | 42 | 13,286 | 55 | 12,348 | 0 | 12,348 | 0 |

With six reserved slots per layer, strict restoration eliminates 2,385 of 2,398 repairs. Increasing the reserve to 42 eliminates the last 13 repairs but adds 490 demand reads. Ordinary LRU uses 12,150 reads on these requests without any requirement on the final roster. How we choose the other entries matters as much as the number of repairs.

Fitting a split on seven prompts and evaluating on the eighth cuts the total number of repairs on all four trajectories when the budget is 40 slots. On the usual Carry trajectory the count drops from 561 to 487. The sign reverses on all four trajectories at both 160 and 240 slots. At 160 the usual Carry count rises from 33 to 53, and the short Carry count from zero to 16. Use a uniform reserve as a baseline and count demand reads as well as repairs.

### Can a cache minimize repairs and still make good evictions?

Yes, with a fixed number $s$ of occupied slots outside a compulsory roster. Use a single order for both operations. The [ordered algorithm](../luckyroute/strict_cache.py) first moves the selected lists to the front, including all rejected rows. Serve the first $C$ IDs of that order from memory. After acceptance, move the first $C-s$ IDs of the **committed** order to the front, leaving the remaining entries in their relative order. This implements the minimum-repair placement above. The spare slots retain recent demand, even when some demand came from discarded drafts.

Let $T$ be the unavoidable repair count summed across calls. An exact offline comparator alternates the demand and the next compulsory roster as two simultaneous sets per call, then applies farthest-future eviction. The [proof and numerical checks](paper/strict_restoration.pdf) give two guarantees at equal capacity and with the same initial cache.

- The ordered rule pays at most $T+(s+1)(\mathrm{OPT}-T)$. This factor is tight for deterministic policies. The key is to account only for differences in the $s$ spare positions at call boundaries.
- For an input fixed independently of the draws and $s\ge1$, [random marking](../luckyroute/marked_cache.py) achieves a factor at most $1+3H_s$ on the residual cost, where $H_s$ is the harmonic sum. The lower bound is $H_{s+1}$. One label follows each position outside the logical roster. Whenever an expert enters the roster its label can transfer to an expert that leaves. This lets a standard marking argument apply despite the changing roster. The unmarked residents form a uniform sample from a known pool. We sum their exact hit probabilities over the fixed input.

**Which should we measure live?** On the usual Carry trajectory, the [ordered rule](../benchmarks/results/strict_cache.json) and the ID-based rule make the same number of repairs for every prompt. Which IDs survive still matters. At six spare slots per layer, recency saves 162 reads relative to ID order. At 42 it saves 891 and uses 297 fewer than unconstrained LRU on the same demands. Even one spare slot saves eleven reads relative to ID order here. The [marking policy](../benchmarks/results/marked_cache.json) has one win, four ties and eleven losses against the ordered rule over the four trajectories and four slack settings. Use the ordered policy as the first live control. Testing a smaller compulsory roster must include any change in model decisions.

| Spare slots per layer | Repairs | ID order | Ordered | Marking, expected | Offline, strict |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,398 | 15,684 | 15,684 | 15,684 | 15,684 |
| 1 | 561 | 13,133 | 13,122 | 13,122 | 12,354 |
| 4 | 33 | 12,347 | 12,193 | 12,226.50 | 10,066 |
| 6 | 13 | 12,267 | 12,105 | 12,149.67 | 9,526 |
| 42 | 0 | 12,744 | 11,853 | 11,920.15 | 8,250 |

**Fitting total cost.** We also measure total reads under the ordered rule at each reserve from zero through eight per layer. We choose a split that minimizes the sum on seven prompts and evaluate on the eighth. With 160 spare slots, fitting costs 12 extra reads on the usual Carry trajectory (12,193 to 12,205) and four extra on the short trajectory (11,750 to 11,754). Under Reset the increases are 14 and two. Across the four traces this change costs at most 0.12% of the uniform total. The larger opportunity here is to decide which experts occupy the spare slots.

## Account for the physical working set

[Block replacement replay](../luckyroute/block_cache.py) starts every 512-position span from the same initial roster. All distinct demands in each block must coexist until that block finishes. We charge one unit per new expert and layer with no prefetch, bypass, variable-size pages, overlapped transfers or startup charge. LRU evicts the least recently used unpinned expert. Decayed LFU multiplies resident counts by 0.96 per block, gives each requested expert one vote and resets a newly admitted expert to one. Ties favor older entries for eviction, then lower IDs.

An offline schedule evicts the unpinned residents whose next uses are farthest away. To see why this minimizes loads under the stated contract, consider a schedule retaining a later-use entry while evicting an earlier one. Exchange them until one is removed or requested. If both are requested together the miss count ties. If the nearer entry is requested alone, the exchanged schedule saves a miss. It can spend that saving later if the farther entry must be loaded before the schedules coincide. Repeating the exchange gives the farthest-use schedule. Dynamic programming over all feasible cache states independently checks this result for all 14,641 four-block sequences with two slots and four IDs, and for randomized larger cases.

### Development on fixed gate inputs

The first 2,048 positions of the initial WikiText-2 schedule supply the prior. The next 6,144 supply the [development comparison](../benchmarks/results/history_development.json). Each 512-position span starts a new history. We explored the history weight and window on these inputs. All rows below use a window of sixteen blocks.

| History weight | TV limit | Initial-mask misses | Moving-mask misses | Roster changes | LRU loads | LFU loads | Offline minimum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.235078 | 33,412 | 33,412 | 0 | 21,975 | 21,660 | 11,283 |
| 1 | 0.235078 | 49,234 | 17,993 | 15,243 | 21,887 | 21,640 | 11,628 |
| 4 | 0.235078 | 66,764 | 12,222 | 38,730 | 25,083 | 24,910 | 14,062 |
| 4 | 0.300000 | 62,948 | 7,713 | 38,730 | 21,546 | 21,463 | 12,273 |
| 16 | 0.235078 | 80,640 | 10,673 | 67,551 | 29,575 | 29,483 | 17,543 |

Optimizing the moving-mask count alone would rank the most aggressive history update ahead of the fixed roster at the same ceiling. It would cost 7,823 more simulated LFU loads. For weight four we therefore selected a ceiling from seven values by proximity to the fixed roster's LFU count. The selected ceiling of 0.30 allows more local error. Weight one already gives a close cost comparison at the original ceiling. Both choices must be checked on new model forwards.

### New model forwards and replacement replay

All six arms used the same sixteen 512-position WikiText-2 passages starting at offset 11,264 with stride 8,192. The model recomputed its hidden states under each policy. The native control reproduced all 640 layer checks. The [paired analysis](../benchmarks/results/history_summary.json) resamples entire passages 10,000 times with seed 702. Intervals below are marginal 95% bootstrap intervals with no correction for multiple comparisons.

**GPU teacher forcing.** Each row scores 8,192 positions. Vocabulary KL is from native logits to the policy. The final column compares perplexity with the fixed roster at the original gate threshold. A small aggregate difference from native can coexist with many changed top predictions.

| History weight | TV ceiling | Perplexity | Mean KL | Top choice agreement with native | Perplexity change vs. fixed |
|---:|---:|---:|---:|---:|---:|
| Native | — | 4.9423 | 0 | 100% | — |
| 0 | 0.235078 | 5.0133 | 0.08665 | 89.92% | reference |
| 1 | 0.235078 | 4.9949 | 0.07742 | 90.64% | −0.37% [−1.41, +0.73] |
| 4 | 0.235078 | 4.9425 | 0.07235 | 91.24% | −1.41% [−2.58, −0.28] |
| 4 | 0.300000 | 4.9917 | 0.07891 | 90.78% | −0.43% [−1.70, +0.86] |
| 16 | 0.235078 | 4.9546 | 0.07015 | 90.82% | −1.17% [−2.26, −0.02] |

**CPU replacement model.** Replay the recorded demand of each arm from the same pilot roster at every span start. Changes in the logical roster incur no transfers by themselves. Both online replacement policies must admit all demanded IDs. The offline algorithm can inspect the future. Counts exclude the initial fill.

| History weight | TV ceiling | Initial-mask misses | Moving-mask misses | Roster changes | LRU loads | LFU loads | Offline minimum |
|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | — | 170,936 | 170,936 | 0 | 86,754 | 84,605 | 46,932 |
| 0 | 0.235078 | 55,183 | 55,183 | 0 | 31,105 | 30,558 | 16,455 |
| 1 | 0.235078 | 78,215 | 27,537 | 21,718 | 30,606 | 30,094 | 16,639 |
| 4 | 0.235078 | 104,139 | 17,349 | 53,633 | 34,373 | 34,070 | 19,631 |
| 4 | 0.300000 | 98,367 | 10,666 | 53,703 | 29,602 | 29,296 | 17,159 |
| 16 | 0.235078 | 123,597 | 14,260 | 91,991 | 40,561 | 40,303 | 24,290 |

At weight four the moving-mask count falls 68.56% while LFU loads **rise 11.49%** [6.48, 17.73]. Even the offline minimum rises. The moving list favors recent experts that need not be in the physical cache. At the looser TV ceiling the same weight changes LFU loads by −4.13% [−8.03, +0.85] against the fixed roster. Weight one changes them by −1.52% [−4.16, +1.54]. Neither comparison resolves a reduction. For a first serving test, keep the fixed roster as control and include weight one at the unchanged ceiling. It provides a close cost match and a measurable reduction in mean vocabulary KL (−0.00923 [−0.01323, −0.00587]) without changing the local constraint.

## Planned Entry Mask Serving Study Design

This prospective GPU protocol would evaluate verifier gating masks on DeepSeek-V4.1 using greedy generation over 216 GSM8K main train tasks partitioned into 12 groups of 18 items, with two pilot items excluded from evaluation. Decontamination would exclude only earlier calibration items from the initial 216-item plan. A frozen plan ([entry plan](../artifacts/entry_plan.json)) locks item ordering, block assignments, and policy schedules where all six policy orders occur twice. Each group of 18 would use a fresh private worker per policy and one warm-up per worker, and measurement would include logging.

The adapter would separate physical slot lookup, verifier scoring masks, and committed entry credit. The live policy would score against current physical slots with credit reset between verifier calls while intra-call reuse remains, changing both mask and carry relative to static and entry. Both static and entry would carry identical credit across calls over eight committed positions. Static would fix a training list throughout, whereas entry would snapshot layer masks at its first verifier gate after prefill on each request. Host evaluation would read mask bytes at step zero for telemetry, and agreement digests would cover each whole per-request mask across all layers.

The primary estimand would be entry minus static in correct answers per minute across all request time including cuts and errors, excluding startup and warm-up, tested against a sharp null including carryover via two-sided exact order randomization conditional on live position and order counts. Secondary comparisons would contrast entry and static against live, alongside occupancy, overlap with static residents, and digest matches.

## Planned Post-Prefill Replay Diagnostic Design

A second prospective GPU protocol would isolate post-prefill mask reuse using 48 GSM8K main train tasks drawn later across four blocks of 12 items, excluding the prior 216-item serving plan including pilots ([entry replay plan](../artifacts/entry_replay_plan.json)). Each block would run four policies in fixed order: capture, short draft with at most one draft token, replay, and replay with short draft, contrasting with regular draft budgets of at most seven tokens. Private replay workers would record raw temporary frame bytes and aggregate digest telemetry, committing actual physical entry digests and applied scoring digests at step zero.

Replay arms would inject captured per-request masks into verifier scoring without altering physical slot tables, keeping scoring masks aligned with the reference run while physical slots evolve under live traffic. Capture versus replay with short draft would contrast with capture versus short draft, and replay versus capture would serve as a positive control to be evaluated rather than assumed. Validation would check warm-up entries, frame hashes, and termination flags before summarizing exact fingerprint counts and geometry deltas. Key assumptions would include deterministic grading, collision-free whole-mask digests, no inference from equal hashes to equal hidden states, and cache dependence on prior prompts so no cross-request invariance would be tested.

## Charging a price for a first use

The [reference implementation](../luckyroute/priced_reuse.py) asks when repeated evidence should justify the first request for an expert. These experiments assume a fixed resident set with at least $k$ slots, positive total native gate mass, and cold weights that remain usable until the end of the block. Every position may use its native experts and any residents. All other cold IDs are ineligible. Inputs are fixed for the cost analysis. The full-model comparison lets those inputs change.

### Omitting normalized gate weight

Write $w_{te}$ for the normalized native weight of expert $e$ at position $t$ and zero for every other expert. Suppose omitting a native cold expert costs $d_{te}=w_{te}$ or $w_{te}^2$. A new cold request costs $\lambda$ once per expert and block. The objective adds the two costs. Fill any remaining slots with the best available residents. The omitted weight is a lower bound on TV because the new distribution gives zero probability to omitted IDs. Its square per ID gives a different additive objective. Neither objective caps per-position TV.

For any fixed block the offline cost is exactly

$$
\sum_{e\notin H}\min\Big(\lambda,\sum_t d_{te}\Big).
$$

Each expert can be bought on its first appearance or skipped throughout. All such decisions can coexist because the choices retained at any position are a subset of its native $k$ and there are enough residents to complete the set.

This is the [classical ski-rental tradeoff](https://arxiv.org/abs/2308.05067) with variable charges observed before each decision. Request an expert on the first position at which its cumulative charge **exceeds** $\lambda$. Reuse it on later native appearances. If the threshold never fires, the online cost equals the offline cost. Otherwise the earlier charges sum to at most $\lambda$ and the purchase costs another $\lambda$. Summing gives a factor of two for this fixed-input objective. Two equal charges of $\lambda$ attain the bound. A control that tests each charge separately still credits purchases but forgets past omissions.

For calibration, form one sum per block and cold expert. The number of sums strictly above the price is the number of distinct requests. Replace the sum by a maximum for the control. Ties can make some requested budgets unattainable.

### Charging the loss of selection score

Omitting several original experts changes which residents fill the vacancies. The true loss of selection score therefore couples the decisions. Let $V_t(S)=\sum_{e\in S}z_{te}$, with $z$ the original selection key, and write $\ell_t(S)=V_t(X_t)-V_t(S)$. Minimize

$$
\lambda\left|\bigcup_t Y_t\setminus H\right|+\sum_t \ell_t(Y_t).
$$

Initialize residual prices $r_e=\lambda$ for cold experts and zero for residents. At each position select the best $k$ eligible keys $z_{te}-r_e$. Let $q_t$ be their minimum. Charge $a_{te}=r_e$ for a selected cold ID and

$$
a_{te}=\min(r_e,\max(0,z_{te}-q_t))
$$

for an omitted native cold ID. All other charges are zero. Subtract each charge from its residual. A zero residual authorizes a choice in the model. It does not establish physical presence. A tie can exhaust a price even before the first use.

**Instance-specific lower bound.** Each ID's charges sum to at most its price. Any offline schedule pays at least the charges on its selections. Minimize each row's loss plus its charges without coupling the rows. The online selection attains that minimum $b_t$ because selected adjusted keys stay unchanged when the residuals are replaced by these charges, and every other eligible adjusted key remains at most $q_t$. Thus $B=\sum_t b_t$ lower-bounds the offline optimum. The [CPU checker](../luckyroute/priced_reuse.py) independently recomputes each row minimum and debits any positive rounding excess above the budget.

**Worst case.** Each omitted charge is at most $b_t$. To see this, replace the selected element of adjusted key $q_t$ by that omitted element at its original key. The resulting mixed score cannot exceed the native top-$k$ score, so $z_{te}-q_t\le b_t$. There are at most $k$ omissions. The online objective equals $B$ plus earlier omitted charges of experts eventually requested. It is at most $(k+1)B$. This argument also accommodates a zero residual on an omitted tie.

This factor is tight for the rule. At the first of two positions let $k$ cold IDs have key one and the $k$ residents have $k-1$ ones and one zero. Resolve native ties in favor of the cold IDs. Set $\lambda=1+\epsilon$ for small positive $\epsilon$. All residents win the first position, losing one point of score and reducing every cold price to $\epsilon$. Next give each cold ID key $2\epsilon$ and every resident key zero. All $k$ cold IDs are requested. The online cost is $1+k(1+\epsilon)$ while staying resident throughout costs $1+2k\epsilon$. The ratio approaches $k+1$.

**Two controls.** Crediting only previous purchases omits the residual updates for unselected IDs. Alternatively, add $w_{te}$ to the native keys before routing. The native set is unchanged and the resulting key loss equals the original loss plus omitted native probability. The coefficient of one is a design choice in the current key units. Rescaling all keys can change its effect. After the choice, restore original key order and use the unmodified gate scores for mixing.

### Development evidence for prices

The [calibration replay](../scripts/replay_priced.py) saves just the native and resident shortlists for two 512-position passages, with the historical roster. The 40 layers use the same capacity vector as the paper. The first passage fixes a target of 20,743 requests from the parallel TV rule. Key prices use a finite grid because earlier payments can change later choices. The second passage was inspected during development. A new full-model schedule is used for comparison after freezing the policies.

| Rule | Price or TV limit | Pilot requests | Second passage requests | Mean key loss | Mean TV |
|---|---:|---:|---:|---:|---:|
| Original | — | 33,837 | 35,405 | 0 | 0 |
| Parallel TV | 0.235078 | 20,743 | 21,579 | 0.16736 | 0.10687 |
| Uniform with reuse | 0.185 | 20,745 | 22,542 | 0.07657 | 0.10604 |
| Previous purchases only | 0.180 | 20,664 | 22,480 | 0.07654 | 0.10647 |
| Residual price | 0.210 | 20,730 | 22,507 | 0.08108 | 0.10494 |
| Individual weight | 0.131221 | 20,743 | 21,029 | 0.18716 | 0.10865 |
| Cumulative weight | 0.149253 | 20,743 | 21,352 | 0.18141 | 0.11003 |
| Cumulative squared weight | 0.020056 | 20,743 | 21,239 | 0.17791 | 0.10694 |
| Augmented keys with reuse | 0.315 | 20,675 | 22,292 | 0.08132 | 0.10298 |
| Augmented keys with residual prices | 0.375 | 20,748 | 22,272 | 0.09379 | 0.10338 |

The last two columns are averages over the 20,480 layer-positions of the second passage. Its costs differ even at similar pilot budgets. To compare objectives, the [replay output](../benchmarks/results/priced_replay.json) also scores every candidate under each common accounting price. At 0.210 per request with key loss, the residual policy costs 1.108 times its lower bound. The simpler purchase-only control costs 1.091 times the same bound. A competitive guarantee need not identify the best empirical policy. The augmented rule with reuse gives the smallest average TV among the modified policies here. This observation motivated a separate quality measurement.

### GPU check on fresh passages

The [teacher-forced comparison](../benchmarks/results/priced_quality_summary.json) covers 16 further passages of 512 targets each on DeepSeek-V4.1. They start at offset 13,312 with stride 8,192. A GPU forward recomputes the hidden states and vocabulary distributions. The resident mask stays fixed in software. The $U$ column counts distinct cold requests per layer and block, summed over the run. It measures neither disk traffic nor latency. The unmodified path passed 640 native hook checks.

| Policy | Simulated $U$ | PPL | Mean KL | Mean TV | Peak TV |
|---|---:|---:|---:|---:|---:|
| Original | 576,677 | 5.131 | 0 | 0 | 0 |
| Parallel TV | 356,915 | 5.385 | 0.1010 | 0.1059 | 0.2351 |
| Uniform, key order | 359,042 | 5.448 | 0.1273 | 0.1519 | 1.0000 |
| Uniform with reuse | 358,699 | 5.359 | 0.1136 | 0.1139 | 1.0000 |
| Cache-Prior | 353,137 | 5.358 | 0.1154 | 0.1486 | 0.8506 |
| Cache-Prior with reuse | 352,624 | 5.320 | 0.0968 | 0.1094 | 0.8434 |
| Previous purchases only | 357,344 | 5.350 | 0.1134 | 0.1142 | 1.0000 |
| Residual price | 359,127 | 5.352 | 0.1089 | 0.1116 | 1.0000 |
| Individual weight | 352,473 | 5.391 | 0.0944 | 0.1043 | 0.6038 |
| Cumulative weight | 352,044 | 5.444 | 0.1033 | 0.1103 | 0.6948 |
| Cumulative squared weight | 352,517 | 5.373 | 0.0962 | 0.1057 | 0.6537 |
| Augmented keys with reuse | 356,836 | 5.343 | 0.1032 | 0.1096 | 1.0000 |
| Augmented keys with residual prices | 357,117 | 5.374 | 0.1033 | 0.1092 | 1.0000 |

KL compares the unmodified vocabulary distribution to the policy at the same token. TV measures the local change to each expert mixture at its own gate input. The uniform penalty here is 0.185. The separate strong-penalty controls in the same archive use 0.41. Cache-Prior protects one native rank and uses the previously calibrated resident boost of 0.0967 times a layer-specific scale. These pilots targeted similar costs on different samples. The table shows the actual request counts on the new passages.

* **Charging missed value.** At these prices the residual rule makes 0.50% more requests than charging only purchases. Its relative change in PPL is +0.04% with a paired interval of [−2.10%, +1.75%]. The worst-case bound alone gives little reason to prefer it here.
* **Changing the objective.** Squaring individual weights before accumulation improves PPL by 1.31% [0.22%, 2.57%] relative to accumulating the weights themselves. The resulting peak TV of 0.654 is still far above the parallel ceiling. Testing each weight in isolation gives the lowest mean KL of the modified policies in this table.
* **The useful control.** Augmented keys with reuse reduce KL by 0.0104 [0.0046, 0.0166] nats per token versus uniform with reuse. Relative to Cache-Prior with reuse they use 1.19% more requests [0.76%, 1.63%] with PPL changing by +0.43% [−1.22%, +2.10%]. Keep that simpler protected-rank control in subsequent evaluations.

Intervals here resample paired passages 10,000 times with seed 702 and are exploratory across many comparisons. The archive also retains the comparison between the two summation orders and recovery at the stronger penalty.

### What changes when block length is known?

The [finite-horizon policy](../luckyroute/finite_price.py) uses a different price trajectory. Let $w$ be the known number of positions. Each unused cold ID starts with balance $u_e=\lambda$. At row $t$ its effective price is $p_e=u_e/\gamma_t$. Use the same selection and charge rule as above, replacing $r_e$ by $p_e$. Clear the balance on first use. For an omitted ID deduct $\beta_t a_{te}$ from the balance. Residents and earlier purchases always have price zero. The objective still charges the full fee on the first actual request.

The following two checks certify a factor $R$ for **any** input under this objective. They assume exact arithmetic, $0\le\beta_t\le1$ and $\gamma_t\ge1$.

1. Work backwards from $h_{w+1}=0$, setting $h_t=h_{t+1}+(1-\beta_t h_{t+1})/\gamma_t$. Require $h_t\le1$ at every row.
2. At each row require $1+k\beta_t\le R$ and $\gamma_t+(k-1)\beta_t\le R$.

For the first check, suppose the remaining charges after this row are at most $h_{t+1}$ times the new balance. With $a\le u/\gamma_t$ we have

$$a+h_{t+1}(u-\beta_t a)\le h_t u.$$

A first use ends all subsequent charges on that ID. Hence total charges never exceed the fee and the row-minimum lower bound $B$ still holds.

For the second check, reserve $\beta_t a_{te}$ on each omission. When first selected, an ID's earlier reserves plus $\gamma_t p_e$ equal $\lambda$. A row with no first use has key loss $b_t$ and at most $k$ omitted charges, each at most $b_t$. Its loss plus reserves is at most $(1+k\beta_t)b_t$. On a row with a first use there are at most $k-1$ omissions. Loss plus payments on new IDs is at most $\gamma_t b_t$ since $\gamma_t\ge1$. Including new reserves gives the other inequality. Summing pays the actual objective with any unused reserves left over. The result is at most $R B\le R\,\mathrm{OPT}$.

Two schedules illustrate the difference between the worst case and an average.

* **Half discount.** Take $\beta=1-2^{-w}$ and $\gamma=2\beta$. Each omission reduces the effective price by half its charge. The backward check gives $h_1=1$ and $R=1+k\beta$.
* **Two phases.** For the last $\min(k,w)$ rows use $(\beta,\gamma)=(0,R)$. If $w\le k$, set $R=w$. Otherwise use $\beta=(R-1)/k$ and $\gamma=1+\beta$ on the first $w-k$ rows. The backward recursion starts from $k/R$ and repeats $h\gets(1+h)/(1+\beta)$. Its result decreases with $R$. We round the smallest feasible $R$ up on a grid of spacing $2^{-32}$ and recheck every inequality over rational numbers.

The two-phase schedule minimizes the required initial budget **within these two checks**. For $1\le R\le k+1$ and fixed $h=h_{t+1}$, take the largest allowed $\gamma=R-(k-1)\beta$. The sign of the derivative of $(1-\beta h)/\gamma$ in $\beta$ is the sign of $k-1-Rh$. Thus choose zero for $Rh\le k-1$ and $(R-1)/k$ afterwards. The recurrence is nondecreasing in $h$, so these backward choices are optimal by induction. At equality either choice works. This argument places no restriction on other possible proofs or policies.

### Limits of deterministic online pricing

A nested instance of [online set cover](https://www.tau.ac.il/~nivb/download/set-cover-sicomp.pdf) with an option to pay the current loss gives a lower bound. Set $\lambda=1$ and use $k$ cold and $k$ resident IDs. On an active row give the remaining cold IDs and the first $k-1$ residents key $1+c$, the last resident key 1 and previously bought cold IDs key zero. Break ties in favor of cold IDs. The current native set includes every remaining cold expert. Selecting one or more of them allows zero loss. Using only residents loses $c$. Remove all newly purchased IDs from the next active set. When none remain, pad the horizon with resident-only rows.

The nonempty active sets are nested. A single ID in the last one can cover every active row. Therefore the offline cost is $\min(1,\sum_t c_t)$. Although the construction uses the observed purchases, for each deterministic algorithm it specifies a fixed instance of the stated width.

* If $w\le k$, take $c=1$ throughout. Buying all $k$ costs at least $w$. Otherwise each row costs at least one. The two-phase guarantee $w$ is tight in this regime.
* Let $w=(k+1)n$ and $c=1/n$. If all cold IDs are purchased by active row $T$, at most $k$ rows contained a purchase. The cost is at least $k+(T-k)/n$. Divide by $\min(1,T/n)$ to obtain at least $k+1-k/n$, minimized at $T=n$. If some remain, all $w$ rows cost at least $1/n$ apiece. Thus the unrestricted-width factor $k+1$ is asymptotically tight over deterministic algorithms.

For an intermediate width the [game solver](../scripts/audit_price_game.py) permits $c$ to vary in steps of $1/128$. Given a trial ratio $r$, maximize the guaranteed value of online cost minus $r$ times offline cost. The state holds the steps left, remaining cold IDs $m$, and $x=\min(1,\sum c)$. The terminal value is $-rx$, including when $m=0$. For $x'=\min(1,x+c)$ the adversary can stop or choose $c$. The online policy can pay $c$ or buy any number $s$ from one to $m$. Thus, with $V'$ denoting one fewer step,

$$
V(m,x)=\max\left(-rx,\max_c\min\left(c+V'(m,x'),\min_{1\le s\le m}\{s+V'(m-s,x')\}\right)\right).
$$

We use integer-scaled excesses and recover the exact game threshold as a fraction with denominator at most 128. Every terminal path with positive offline cost has this property. The [result](../benchmarks/results/price_game.json) is a lower bound for the full deterministic problem. Only the last two columns are algorithm guarantees. All columns assume $k=6$.

| Width | Nested game | Half discount | Two phases |
|---:|---:|---:|---:|
| 1 | 1 | 4.0000 | 1 |
| 2 | 2 | 5.5000 | 2 |
| 4 | 4 | 6.6250 | 4 |
| 6 | 6 | 6.9063 | 6 |
| 7 | 6.15625 | 6.9532 | 6.5208 |
| 8 | 6.2890625 | 6.9766 | 6.7697 |
| 16 | 6.692913… | 6.99991 | 6.99917 |

The upper bounds in the table are rounded up. These are worst-case cost ratios. They cannot bound perplexity, bytes or time.

**Continuous losses.** The [continuous solver](../scripts/audit_continuous_game.py) removes the grid on $c$. For a trial ratio $r\ge1$ and $n$ rows left, put $d=1-x$ and write $F_{n,m}(d)=V(m,x)+r$. At termination this equals $rd$. One extra available ID can increase the value by at most one. Simulate the smaller game and buy the extra ID at its first active offer, replacing a rental there if necessary. With an empty smaller game simply buy once and stop. Thus buying one ID always weakly dominates buying several. For $n\le m$ we have $F=\max(rd,n)$. To upper-bound it, rent below one and otherwise purchase. If the cumulative offers stay below $d$, all are rented and their cost plus the terminal term is at most $rd$. Otherwise the terminal term vanishes and each row costs at most one. Offering one at every row or stopping immediately attains the bound.

For $n>m>0$, write $F_{n-1,m}(s)=\max(rs,A(s))$ and $H(s)=1+F_{n-1,m-1}(s)$. Here $s=\max(0,d-c)$. At $c\ge d$ the purchase option costs $H(0)=m$. At $c\le d$ stopping dominates $d-s+rs$. It remains to maximize the minimum of $d-s+A(s)$ and $H(s)$ over $0\le s\le d$. The first function decreases, the second is nondecreasing. They cross because $A(0)=H(0)=m$ and $H\ge A$. Parameterize the intersection by

$$d=s+H(s)-A(s),\qquad A_{\rm new}(d)=H(s).$$

Take the maximum with $rd$. The induction starts with constant $A$. Each new segment has slope $H'/(1+H'-A')$ in $[0,1)$, nondecreasing as either input slope increases. Both continuations therefore remain convex, and the change of coordinates is strictly increasing. Rational breakpoints suffice for every rational trial ratio.

The [verified brackets](../benchmarks/results/continuous_game.json) have width $2^{-32}$. At widths seven, eight and sixteen the nested thresholds exceed 6.16227766, 6.29542221 and 6.70658215 respectively. For width eight the nested lower bound and the two-phase upper bound put the general deterministic problem between 6.29542221 and 6.76966590. Solving the nested instance narrows only the lower end of this gap.

### A smaller guarantee by accounting for two rows together

For $k=6$ and width eight, we can improve the deterministic factor without changing the loss. Normalize the fee to one, so a key loss and all prices are divided by the actual positive fee. Express dual charges in units of $1/R$ and write

$$
D=R-k,\quad X=\frac{kR}{k+R},\quad Z=RD,\quad K=k(1-1/R).
$$

Use the smallest upper dyadic approximation with denominator $2^{32}$ to the root in $(6,7)$ of $(R-k)(k+R-1)=k+k^2/(k+R)$. It gives $R<6.750867$. The following proof uses exact checks at this rational value. We make no optimality claim about the new rule.

The price of a new ID on the first row is $X/R$. On the second row use $(Z-x)/R$ if the first row charged this ID $x/R$, including $x=0$ for an unseen expert. Use the same cutoff charges as before. Already bought IDs and residents always have price zero. If two rows charge a still unpaid ID a total of $u/R$, freeze its price at $(R-u)/(kR)$ for the six remaining rows until it is purchased. Thus cumulative charges never exceed one. At a late purchase the scaled dual contribution is $(R-u)/k$, leaving an uncovered fee of at most $(u-D)_+/k$. The row dual also includes the full selection loss. It remains to finance all these possible deficits from the first two rows.

**Two-row check.** Multiply money by $k$ in the following accounting. Let $h,l$ be the numbers of first purchases on rows one and two. The available amount above actual cost in $R$ times the dual is $K$ times the sum of the two losses in units of $1/R$, plus $k$ times the sum of each scaled purchase price minus one. Each unpaid ID needs $(x+y-D)_+$, where $x,y$ are its two scaled charges. If $h=l=0$ the claim follows from $(u-D)_+\le(1-1/R)u$ for $u\le Z$. There are at most $k$ charged IDs per row, each charge bounded by the scaled loss.

Otherwise the following reductions only increase the required amount relative to the available one.

1. If $h>0$, keep only one first purchase in the accounting. Each further purchase gives positive excess and reduces the number of possible omissions. Set the first loss to zero and take $a=X$. If $h=0$, take $a$ equal to the first scaled loss capped at $X$. In both cases there are at most $m=k-h$ first omissions with charges at most $a$. Pad with zero charges.
2. Write $s$ for the sum of the first charges on second-row purchases and $v$ for the second scaled loss. Every second omission is bounded by $v+lZ-s$, the scaled row dual. This is the cutoff inequality above. If $l>0$, setting the second loss to zero is worst for the deficit bound. Raising it by one unit increases the omitted charges by at most $k-l<K$ and makes $K$ available. Suppose $p$ of the $l$ purchases come from first omissions. Replacing their first charges by $a$ is worst. Each unit of increase removes $k$ from the available amount but reduces the bound on the sum of the remaining charge bounds by at most $k-l$. Thus the common bound on a second omitted charge is $b=lZ-pa$. If $l=0$, let $b$ be the second scaled loss capped at $Z$.
3. For $o$ shared omissions, the required amount is at most

$$
(m-p-o)(a-D)_+ +(k-l-o)(\min(Z,b)-D)_+
+o(\min(Z,a+b)-D)_+ .
$$

The available amount is at least

$$
kh(X-1)+(1-h)Ka + k(l(Z-1)-pa) + {\bf1}_{l=0}Kb
$$

in the reduced comparison. Use $h\in\{0,1\}$, $0\le l\le k$, $0\le p\le\min(m,l)$ and $0\le o\le\min(m-p,k-l)$. At most one scalar remains free. The difference of required and available amounts is convex on each interval between the breakpoints $b=Z$ and $a+b=Z$. Testing the interval endpoints with rational arithmetic suffices.

The [checker](../luckyroute/paired_price.py) verifies 248 endpoint cases at $k=6$. The [tests](../tests/test_paired_price.py) also solve linear programs before reducing the losses or equating the charges, covering all purchase counts at $k=3$ and the binding cases at $k=6$. At the first row alone $X\ge1$ already covers each fee. Thus every prefix obeys the bound using the remaining length of the original eight-position block. The proof tracks how many previously omitted IDs can still claim a deposit after a new purchase. The two separate row checks discard that information.

### Why the same bound holds for every $k\ge3$

The finite check above also has a short analytic proof. For $k\ge3$ take $w=k+2$ and any $R$ between the root in the two-row construction and $k+1$. There is one root in this range's parent interval $(k,k+1)$ since the left side of the defining equation increases and the right side decreases. At $D=3/4$ the left side is strictly smaller, so $D\ge3/4$. Put $T=Z-D$ and $A(u)=(u-D)_+$. Then

$$
X\in[k/2,k/2+D/4],\qquad Z-X\ge k/4+3/8>1,\qquad
KZ=kT,\qquad k(X-1)-KX=-X.
$$

In particular $X-k+(k-1)D\ge0$ and $2(Z-X)+T\ge k$.

First suppose there was a first purchase on row one and none on row two. Put $a=X$. The requirement is affine in the overlap $o$, so it suffices to check $o=0,k-1$. At $o=0$, $kA(b)\le Kb$ and $(k-1)A(X)\le k(X-1)$. At $o=k-1$ the requirement is $A(b)+(k-1)A(\min(Z,X+b))$. The deficit is convex up to $b=Z-X$ and nonincreasing thereafter since $K\ge1$. At zero the previous check applies. At $Z-X$ there is equality by the identities above.

Now suppose $l\ge1$. If $l>m$ then $h=1,l=k$, there are no remaining omissions in row two and even taking $p=m$ makes all new payments profitable. Otherwise it is worst to set $p=l$. Increasing $p$ by one removes a first omission, possibly shared. The loss of required credit for that omission is at most $a$, because $A(\min(Z,a+b))-A(\min(Z,b))\le a$. Lowering the second charge bound by $a$ reduces the requirement by at most another $(k-l)a$. Available credit falls by $ka$, at least as much. This also justifies the $l>m$ case by taking $p$ up to $m$.

For $l=1$, write $b_1=Z-a$. A pair of first and second omissions requires at most $T$ whether they share an ID or not, since $A(a)+A(b_1)\le T$. If $h=0$, the available credit $Ka+k(b_1-1)$ is least at $a=X$, where it covers $(k-1)T$ by the defining inequality for $R$. If $h=1$, set $a=X$. Available credit drops by $X$. Pair $k-2$ omissions and leave one second omission unpaired. Its requirement is $A(Z-X)=T-X$, so the required bound also drops by $X$.

For $l>1$, each additional purchase removes a pair from this count, reducing the bound by $T$. Raising the second bound from $b_1$ to $lb_1$ can add at most $(k-l)(l-1)b_1$ across the remaining omissions, paired or otherwise. Available credit increases by $k(l-1)(b_1-1)$. Thus the guaranteed surplus grows by at least $(l-1)(lb_1+T-k)\ge0$. This covers all cases and removes the dependence of the proof on the enumeration limit in the code.

At $k=6$ these checks certify $R=14497376353/2147483648$. The [CPU replay](../benchmarks/results/paired_price.json) independently checks 40,960 prefixes per objective and policy on the reserved 1,024-position sample described below. At fee 0.210 the two-row policy uses 58,120 loads against 59,148 for two phases. Cost divided by the offline optimum falls from 1.18568 to 1.17790. With the extra mixture term and fee 0.375, loads again fall (65,286 to 64,488), but relative cost rises from 1.20375 to 1.20504. Both policies are more expensive on this sample than the simpler half discount. The theoretical improvement reduces a worst-case bound by 0.28%. It is not a deployment recommendation.

### Exact offline cost on recorded keys

The [offline solver](../luckyroute/priced_oracle.py) folds each singleton cold ID into its only row at key $z-\lambda$. Every purchased repeated ID can be retained on all its native appearances, since it already outranks any nonnative substitute. In a row with $m$ such purchases, complete the selection using the best $k-m$ items of a fixed list of residents and adjusted singletons. One additional purchase displaces a weakly better filler as $m$ increases. Its marginal benefit therefore decreases as the chosen set grows.

Discard an ID when even its largest possible marginal is no greater than its fee. Include it when its smallest marginal covers the fee. Where neither applies, branch on inclusion and exclusion, using the sum of remaining positive marginal gains to bound improvement. The worst case is exponential in the number of repeated cold IDs. We evaluate only small blocks. Convert the actual binary inputs and fee to integers on a common dyadic scale, then independently reconstruct the loss and charged union from the selected IDs. The second 512-position passage at fee 0.210 requires just 19 branches in 2,560 layer-blocks.

### Learning what a purchase can save

Two observations motivate the [lookup policy](../luckyroute/continuation_price.py). A repeated ID can still be cheap to replace. Also the value of a purchase vanishes at the final position of a block. For a given native cold ID $e$, solve the **training** suffix strictly after $t$ twice, initially with no purchases and then with only $e$ prepaid. A prepaid expert remains eligible only on native appearances. The difference in optimal costs lies between zero and $\lambda$ because prepayment removes at most one fee. We divide by $\lambda$ to label the example. These labels ignore other outstanding purchases. They estimate marginal savings in an empty state.

Pool examples from the first 512 positions across all 40 layers. Start with the mean for each position within a block. Refine by the number of previous native appearances of the ID (zero, one, two or more), then by native key rank, then by the margin over the highest nonnative resident divided by the training fee. Margin cut points are 0.25, 0.5 and 1. At every refinement add 16 observations at the parent mean. The final 576-entry table occupies 2,304 bytes at float32. The cheaper occurrence control uses a binary future-appearance label with the same features. The position control ignores the refinements. All inference features are available at the current position.

With estimated value $v\in[0,1]$ use $\lambda(1-v)$ before purchase and zero thereafter. A protected version clips this offer into $[r_e/2,r_e]$ using the residual balance above, charges omissions in full, and clears the balance on selection. Even for arbitrary predictions, a first purchase can be paid for by the earlier omission charges plus at most twice its row charge. With at most $k-1$ omissions on a purchase row the same accounting yields $2+(k-1)=k+1$. This is a bound for a single advised policy. [Combining multiple online predictors](https://proceedings.mlr.press/v202/antoniadis23b.html) is a different objective.

The [development comparison](../benchmarks/results/continuation_replay.json) fixes one fee per objective for **every** row in the table. Each cell is total cost divided by the exact offline minimum, on the second passage. A ratio of one would match hindsight.

| Method | Key loss, fee 0.210 | Augmented key loss, fee 0.375 |
|---|---:|---:|
| Purchase credit only | 1.1133 | 1.1570 |
| Residual | 1.1040 | 1.1340 |
| Half discount | 1.0750 | 1.0967 |
| Two phases | 1.1635 | 1.1915 |
| Occurrence | 1.0573 | 1.0686 |
| Suffix value | 1.0568 | 1.0689 |
| Protected suffix value | 1.0605 | 1.0745 |

The two-phase schedule has the best worst-case guarantee here but pays for too many experts on these traces. At the key fee it requests 30,881 experts compared with 22,248 offline. Occurrence and suffix value have similar costs. The latter needs substantially more calibration work. For a separate teacher-forced test, the [calibration file](../artifacts/continuation_plan.json) keeps these training labels fixed and varies the execution price on the pilot to target 20,743 requests. The [sweep](../scripts/replay_continuation.py) evaluates all prices on two shortlists, then rechecks each chosen price with the full expert array.

### Do continuation estimates help on new inputs?

The [comparison](../benchmarks/results/continuation_summary.json) separates two questions. We use a new schedule starting at offset 9,216, with sixteen 512-target WikiText-2 spans separated by 8,192 tokens. The policy tables come from the original pilot.

**CPU replay at a fixed price.** The [collector](../benchmarks/continuation_quality.py) saves the native and resident shortlists for the first 64 positions of each span under the original model. This gives 5,120 layer-blocks. An exact offline search takes 24 branches for selection keys and 11 after adding the native weights. Costs below are divided by each objective's own offline optimum. The price is fixed within a column.

| Policy | Key loss at 0.210 | Key plus mass at 0.375 |
|---|---:|---:|
| Previous purchases only | 1.11624 | 1.16182 |
| Residual | 1.10677 | 1.13788 |
| Half discount | 1.08264 | 1.10567 |
| Two phases | 1.18568 | 1.20375 |
| Occurrence | 1.06258 | 1.07387 |
| Suffix value | 1.05936 | 1.07239 |
| Protected suffix value | 1.06358 | 1.07844 |

At the unmodified key fee, the offline solution uses 40,873 loads. Suffix value uses 44,840 and occurrence 46,407. The cost advantage of predicting savings over predicting a repeat is small. Protecting the estimate narrows the set of possible choices and removes that advantage on both objectives.

**Model outputs on GPU with simulated residency.** Here each rule uses its own execution price to approach a common pilot demand. The 13 modified policies range from 20,664 to 20,804 pilot requests. We recompute the entire model for all 8,192 targets per policy, including the original, and verify native gates 640 times. $U$ counts logical requests under the fixed roster. KL is full-vocabulary divergence from the original in nats. The forward pass has 512 positions with logical groups of eight. It does not measure serving throughput.

| Policy | $U$ | Perplexity | KL | Top token agreement |
|---|---:|---:|---:|---:|
| Original | 576,817 | 4.2929 | 0 | 100% |
| Parallel TV | 355,265 | 4.4926 | 0.1017 | 89.40% |
| Uniform + reuse | 359,853 | 4.4974 | 0.1150 | 88.60% |
| Purchases only | 358,383 | 4.5176 | 0.1144 | 88.56% |
| Residual | 360,382 | 4.4944 | 0.1140 | 88.79% |
| Half discount | 360,133 | 4.4624 | 0.1113 | 89.01% |
| Position | 360,595 | 4.4999 | 0.1108 | 88.71% |
| Occurrence | 359,504 | 4.4959 | 0.1022 | 89.47% |
| Suffix value | 360,605 | 4.4516 | 0.1016 | 89.10% |
| Protected suffix value | 362,087 | 4.4452 | 0.1039 | 88.94% |
| Key plus mass, residual | 356,896 | 4.4839 | 0.1079 | 89.05% |
| Key plus mass, occurrence | 357,741 | 4.4505 | 0.0977 | 89.75% |
| Key plus mass, suffix value | 357,610 | 4.4498 | 0.0948 | 89.83% |
| Key plus mass, protected | 357,787 | 4.4460 | 0.0991 | 89.33% |

Suffix value reduces perplexity by 1.46% relative to past purchases alone (paired 95% span interval $[-2.55,-0.34]$%) while increasing requests by 0.62%. Relative to occurrence the change is $-0.99$% $[-2.41,+0.23]$%. Adding native mass to suffix value reduces KL by 0.0068 nats $[-0.0112,-0.0027]$ and uses 0.83% fewer requests. The perplexity change is $-0.04$% $[-1.79,+2.06]$%. With that extra term, occurrence and suffix value differ by just 0.014% in perplexity. The intervals resample the same sixteen spans and do not adjust for the number of comparisons.

For a cheap predictor, the occurrence table with the extra mass term is a reasonable first experiment. Against Uniform + reuse, it reduces KL by 0.0173 nats $[-0.0246,-0.0104]$ and uses 0.59% fewer logical requests. Its perplexity change of $-1.04$% $[-2.78,+0.75]$% is less certain. All modified policies raise perplexity relative to the original model.

### Checking an entire proposed route

A price clip protects each expert independently. We can instead test the proposed **set** and allow poor local choices when earlier positions have left enough budget. This setting is related to [online computation with untrusted advice](https://arxiv.org/abs/1905.05655). We allow any causal proposal that respects eligibility and cardinality. The comparison uses the same fixed keys for both policies.

The [first test](../luckyroute/advice_guard.py) keeps an unpaid amount $u_e$ and an unspent charge budget $d_e$ on each cold expert, both initially $\lambda$. Its invariant is $h_t u_e\le d_e\le u_e$. With the two-phase schedule let

$$p_e=\frac{d_e-h_{t+1}u_e}{1-\beta_t h_{t+1}}.$$

The denominator is positive for this schedule. The backward recurrence gives $u_e/\gamma_t\le p_e\le d_e$. Compute a reference top-$k$ using these prices. At its cutoff $q_t$, give every native cold ID the charge $a_e=\min(p_e,(z_e-q_t)_+)$. This equals its price when selected by the reference. Write $b_t$ for the minimum of key loss plus the selected charges. For any eligible proposal $Y$ calculate

$$C_t(Y)=\ell_t(Y)+\sum_{e\in Y}u_e+\beta_t\sum_{e\in X_t\setminus Y}a_e.$$

Start with $S=0$. Accept if $C_t(Y)\le S+R b_t$. Otherwise minimize $C_t$ by selecting the best $k$ keys $z_e-u_e+\beta_t a_e$. The reference top-$k$ itself satisfies $C_t\le R b_t$ by the two row inequalities. The minimum therefore always fits. Replace $S$ by $S+R b_t-C_t$ for the actual choice. On omission subtract $a_e$ from $d_e$ and $\beta_t a_e$ from $u_e$. On purchase clear both. The price formula preserves the invariant even when the proposal disagrees with the reference.

The running sum of $C_t$ equals actual cost plus deposits on experts still unpaid. Every prefix thus costs at most $R\sum_t b_t\le R\,\mathrm{OPT}$ for that prefix. Always minimizing $C_t$ gives a useful independent baseline. In that case $S$ never decreases.

### Keeping close to a known baseline

The worst-case factor still permits a poor proposal to consume too much of the available budget. The [second test](../luckyroute/shadow_guard.py) runs the minimum-cost baseline on the same inputs. Denote its actual cumulative cost by $F_t$, its purchased cold set by $B_t$, and its unspent budget by $S_t$. Use $G_t$ and $A_t$ for the cost and purchases of the actual policy. Impose both limits on every prefix using $\rho\ge1$.

$$
G_t+\lambda |B_t\setminus A_t|\le
F_t+\min((\rho-1)F_t,S_t).
$$

The second term on the left reserves the cost of following the baseline later. Without it, renting for 0.75 would appear safe when the baseline buys for 1. If the same ID becomes essential on the next row, its purchase raises our cost to 1.75 while the baseline still costs 1.

To see why the test always admits a choice, combine both fees on the left into $\lambda|A_t\cup B_t|$. Taking the baseline's current decision increases that union by at most the number of new baseline purchases and incurs the same row loss. The extra allowance on the right never decreases. Induction proves feasibility. Both $\rho F_t$ and $R\,\mathrm{OPT}$ bound the actual objective.

For a current choice, only new purchases outside $A_{t-1}\cup B_t$ increase the charged union. Subtract $\lambda$ from their keys. To retain exactly $j$ proposed experts as cheaply as possible, take the top $j$ adjusted keys among them and the top $k-j$ outside them. Pick the largest feasible $j$. This maximizes current overlap. An ablation discards the entire proposal on failure and minimizes the current charge. Neither procedure sees the future.

At $\rho=1$ the test can force the baseline. Starting from equal histories, the baseline chose keys with discounts between zero and the full fee and no charge for earlier purchases. The combined test makes its winners no more expensive and the other candidates no cheaper. If the baseline optimum is unique, it remains the unique feasible choice at zero slack. Inductively, a strict per-prefix match can leave no room to improve.

### Development check

The [replay](../scripts/replay_advice.py) checks all eight prefixes of each block with an independent lower-bound calculation. The shadow tracks both limits. The proposal policy keeps its own purchases even after rejection. Each cost below is relative to the offline minimum for the key objective at fee 0.210 on the second development passage. Retention is the fraction of 122,880 proposed IDs kept, counting each layer-position separately.

| Proposal | No check | First test | Both limits at 1.05 | Retention |
|---|---:|---:|---:|---:|
| Suffix value | 1.05675 | 1.05675 | 1.05873 | 99.17% |
| Occurrence | 1.05730 | 1.05730 | 1.05882 | 98.72% |
| Weakest shortlist | 9.81731 | 3.76747 | 1.08572 | 43.77% |

The negative control selects the six lowest keys from the union of the native and best resident lists. It never uses placeholder values for unrecorded IDs. The first test accepts every suffix and occurrence proposal, and 9,413 of 20,480 negative-control proposals. Minimizing $C_t$ alone costs 1.07061 times the offline optimum, as does the shadow with $\rho=1$ on these data. With $\rho=1.05$, whole-set rejection costs 1.05925 for suffix value and 1.07062 for the negative control. Preserving more IDs can help a useful predictor and hurt when predictions are poor. These are CPU comparisons on archived keys. They measure no device time or vocabulary loss.

### What the safeguards retain on new inputs

The [independent sample](../benchmarks/results/advice_replay.json) repeats the comparison on the 5,120 new layer-blocks. Each policy faces 40,960 decisions and 245,760 proposed ID positions. All ratios in a row use the same fixed keys, price and offline objective. The two-limit column uses $\rho=1.05$ with maximum-overlap repair.

| Loss | Proposal | No check | First test | Two limits | IDs kept |
|---|---|---:|---:|---:|---:|
| Key | Suffix value | 1.05936 | 1.05936 | 1.06358 | 98.96% |
| Key | Occurrence | 1.06258 | 1.06258 | 1.06412 | 98.40% |
| Key | Weakest shortlist | 8.83422 | 3.78816 | 1.08924 | 49.58% |
| Key plus mass | Suffix value | 1.07239 | 1.07239 | 1.07689 | 98.90% |
| Key plus mass | Occurrence | 1.07387 | 1.07387 | 1.07697 | 98.40% |
| Key plus mass | Weakest shortlist | 6.17553 | 3.94688 | 1.11108 | 49.31% |

The reference costs 1.07493 and 1.09627 times the respective optima. The first safeguard again admits every learned proposal. The second retains 38,467 entire suffix-value decisions on keys and repairs 2,493. The 5% limit applies to the running bill relative to the reference, not the distance to the offline optimum. Relaxing it to 25% reduces the key ratio for suffix value to 1.05983 but increases it for the negative control to 1.23630. This is a trade-off between following predictions and limiting the damage of a bad predictor.

### Buying under an additive loss with a known horizon

The additive objective has a sharper solution than the general key-loss problem. It separates by cold expert. We can characterize **every safe buying probability** for offers strictly between zero and the purchase price, then choose among them using a prediction. The guarantee is in expectation against a sequence fixed independently of the draws. As in [ski rental with tail risk](https://arxiv.org/abs/2308.05067), an expectation guarantee alone does not control the worst realized run. Here each position reveals a possibly different omission cost. The entire price list is unknown.

Divide offers by a positive fee $\lambda$. A native cold ID at row $t$ offers $c_t=w_{te}/\lambda$ or $w_{te}^2/\lambda$. Absence gives zero. Before its first request we can pay $c_t$ to omit it, or pay one to keep it now and on every later native appearance. The offline optimum is $\min(1,\sum_t c_t)$. A zero fee permits the original assignment everywhere.

**Deterministic reference.** For a horizon of $w$ positions, let $r$ solve $\sum_{i=1}^w r^{-i}=1$. Buy when $r c_t+(r-1)\sum_{j<t}c_j\ge1$. This is the two-phase rule above specialized to one ID. A direct check also proves the bound. Before any purchase the cumulative offers are at most $\sum_{i=1}^t r^{-i}$. Just before purchase this sum is at most $r-1$. The buying test bounds $1+\sum_{j<t}c_j$ by $r\sum_{j\le t}c_j$, and the preceding inequality bounds it by $r$. If no purchase occurs, the total is at most one. Conversely, offer $r^{-i}$ on the first $w-1$ rows and one on the last row. Stop at an early purchase by padding with zeros. At each possible stopping point the ratio is at least $r$. The [implementation](../luckyroute/mass_rounding.py) rounds $r$ up on the same dyadic grid as the key-loss rule.

**Randomized reference.** For an integer horizon $w\ge1$, the smallest worst-case expected factor is

$$
R_w=\frac{1}{1-(1-1/w)^w}.
$$

For $w=8$ this is $16777216/11012415\approx1.523482$. The deterministic factor is about 1.996031. These statements assume arbitrary nonnegative offers. The witness can use a single cold ID. To realize it with normalized weights, scale the fee to put the required weight below one, include $k-1$ native residents and leave one replacement resident. The result is about the additive objective. In particular it does not improve the bound for the loss of key sum.

### A feasible interval for each buying decision

Write $s$ for total offers so far, $q$ for the probability that the ID remains unpaid, and $A$ for the expected rental cost already incurred. Expected total cost is $A+1-q$. Every prefix must obey $A+1-q\le R\min(1,s)$, since the future can be zero. We allow $R\ge1$ and consider the existence of a continuation against **all** future offers. When $n\ge1$ positions remain, define

$$
M_n(s)=
\begin{cases}
(1-(1-s)/n)^n,&s\le1,\\
s,&s>1,
\end{cases}
\qquad D_n(s)=R(1+s-M_n(s))-1.
$$

**Exact continuation test.** In addition to the prefix constraint, we need precisely $A\le D_n(s)$. Given the next offer $0<c<1$, choose any $q'\in[0,q]$ satisfying

$$
 A+1-(1-c)q'\le R\min(1,s+c),\qquad
 A+cq'\le D_{n-1}(s+c).
$$

Drop the second test on the last position. Keep $q'=q$ on zero offers and buy with certainty for $c\ge1$. The update is $(s+c,q',A+cq')$. The term $cq'$ charges only paths still unpaid **after** the decision. Given a surviving ID, purchase with probability $1-q'/q$.

*Proof.* With one row left, an offer of one forces $A+1\le R$, equal to $A\le D_1(s)$. Renting below one and buying otherwise attains this bound together with the prefix constraint. Once $s\ge1$ the same condition suffices for any horizon by buying on the next positive offer.

Suppose $s<1$ and $n\ge2$. The first inequality requires at least

$$q_*=\max\left(0,\frac{A+1-R\min(1,s+c)}{1-c}\right)$$

survival. This fits under $q$ because $R\ge q$ and $A+1\le R$. The smallest permitted survival also minimizes future rent debt. If $s+c\ge1$, buying outright is feasible. Otherwise substituting the untruncated lower bound into the second test gives

$$A\le R\big(1+s-(1-c)M_{n-1}(s+c)\big)-1.$$

Truncation at zero is harmless for sufficiency since $D_{n-1}(s+c)\ge D_n(s)$. For necessity even the untruncated lower bound must fit. Over $0\le c\le 1-s$, the maximum of $(1-c)M_{n-1}(s+c)$ equals $M_n(s)$. The product has $n$ factors with sum $n-1+s$. They are equal at $c=(1-s)/n$. This proves the induction. For a zero offer the old survival remains feasible by the same monotonicity. At the initial state $s=A=0$, $q=1$, $n=w$, the condition becomes $R\ge R_w$. The lower bound uses fixed sequences of offers $1/w$ followed by one on the last row, plus all the prefixes padded by zeros. It never observes a realized purchase.

The eager rule takes $q_*$ at every positive offer. As long as survival is positive this yields $q'=(q-R_w c)/(1-c)$, with negative values clipped at zero. Equivalently, for $w>1$ set $P=\prod_{j\le t}(1-c_j)_+$ and use $q_t=[R_w(1-(1-1/w)^w/P)]_+$, with zero survival at $P=0$. The delay rule chooses the largest feasible survival for offers below one. **Projection** picks the endpoint closest to the proposed decision. A proposed purchase takes the smallest survival, an omission the largest. Any advice based only on the fixed prefix and the frozen training table is allowed. Advice may be incorrect. The proof does not allow using future inputs or conditioning the proposed thresholds on realized purchases.

### Estimating future loss and spreading requests

The [predictor](../luckyroute/mass_advice.py) is a backward calculation on the first 512-position pilot. Start each ID's unpaid continuation cost at zero after row eight. At each earlier row, regress the cost of the **later policy** on features available now. Use the row index, the number of earlier native appearances capped at two, native key rank and offer band. The band boundaries are 0.25, 0.5 and 1 in training-fee units. Starting from the positional mean, each refinement adds 16 observations at the parent mean. Clip the predicted credit $v$ at one. Retain the full realized cost in the targets, even if it exceeds one.

A positive offer warrants a proposed purchase when $c_t+v\ge1$. To update the training target for the preceding position, set it to one on a proposed purchase and otherwise add the current offer to the previous target. A missing ID leaves the target unchanged. Only training runs backwards. The resulting 576 float32 values occupy 2,304 bytes per objective. The training fee also fixes the input bins when the decision fee changes.

**Systematic rounding.** At each row sort the still unpaid IDs by decreasing native weight. Write $p_i$ for each conditional purchase probability and let $P_j=\sum_{i\le j}p_i$. Draw one fresh $U$ uniformly in $[0,1)$ and take differences of $\lfloor P_j+U\rfloor$ starting at zero. Each difference is a bit of conditional mean $p_j$. Induction gives the intended survival of every ID despite dependence within the row. This argument requires fresh randomness given the past. Reusing the same offset at every row would condition the next draw on survival.

The total purchase count takes just the two integers bracketing its conditional mean. These minimize variance among integer counts with that mean. For weights $a_1\ge\cdots\ge a_k\ge0$, write $a_{k+1}=0$. The weighted purchase sum is $\sum_j(a_j-a_{j+1})\lfloor P_j+U\rfloor$. Its conditional range is at most $a_1$. The result concerns first purchases in this row. It does not minimize total block variance or bound the change of the renormalized mixture.

The [tests](../tests/test_mass_rounding.py) compare the buying recursion against the product formula, enumerate price and advice sequences, and solve independent linear programs on the lower-bound paths when SciPy is available. The [replay](../scripts/replay_mass_rounding.py) checks each positive-cost prefix and reports analytic expected purchases before sampling. The sampled histograms use 32 draws per trajectory. The common-fee comparisons use the cumulative policy's original fees. A second comparison picks each policy's decision fee on the pilot to target 20,743 expected purchases. Changing fees changes the objective, so the relevant quantities there are the actual request totals and omitted weights.

### Does a bound improve an ordinary prediction?

On the [same independent sample](../benchmarks/results/mass_rounding.json), the following **CPU** quantities are analytic expectations. Decision fees differ across rows. We matched the pilot request target for each rule and do not use the resulting cost ratios to rank performance across fees. Peak is the largest ratio of expected cost to offline optimum over positive-cost prefixes of individual IDs. Omission is always the sum of omitted original weights, even when the policy uses squared charges.

| Policy | Requests, linear | Omission | Peak | Requests, squared | Omission | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Single offer | 43,372 | 3,848.2 | 5.894 | 43,372 | 3,848.2 | 5.312 |
| Cumulative | 42,257 | 4,292.0 | 2.000 | 42,873 | 4,004.8 | 2.000 |
| Deterministic optimum factor | 42,712 | 4,052.5 | 1.996 | 43,097 | 3,894.5 | 1.996 |
| Eager | 42,017.2 | 4,934.2 | 1.523 | 42,517.9 | 4,381.3 | 1.523 |
| Delay | 41,860.2 | 4,609.0 | 1.523 | 42,492.2 | 4,151.5 | 1.523 |
| Project deterministic | 42,343.6 | 4,300.4 | 1.523 | 42,858.5 | 3,984.7 | 1.523 |
| Learned | 42,564 | 3,605.6 | 2.797 | 42,962 | 3,549.6 | 3.073 |
| Project learned | 42,258.7 | 3,972.4 | 1.523 | 42,820.6 | 3,764.5 | 1.523 |

With linear charges, projecting learned proposals adds fewer than two expected purchases over cumulative admission while reducing omitted mass by 7.45%. Following the proposals without projection omits less weight but exceeds the twofold ratio on some prefixes. The optimum expected worst-case factor by itself leaves considerable choice. Eager and projected learned decisions differ by more than 960 units of omitted weight.

In the separate sampling experiment the variance of first purchases per row falls from 0.961 to 0.782 for eager linear admission with systematic rounding. The fraction of rows with three or more purchases falls from 8.09% to 5.98%. For projected learned decisions the variance falls from 1.278 to 1.222 and the corresponding fraction moves from 11.20% to 10.98%. These are pooled frequencies over 32 draws and the same gate trajectories. Delaying a purchase can move subsequent decisions to a different row.

### Does the additive policy improve full-model predictions?

The [held-out comparison](../benchmarks/results/rounding_summary.json) uses 16 additional passages from the WikiText-2 test split with 512 scored positions each. The [fixed plan](../artifacts/rounding_plan.json) specifies the positions, training tables, decision fees and seeds before scoring. Each passage has nine deterministic runs and three draws for each of three randomized rules. The 288 full DeepSeek-V4.1 forwards run on the M2 Ultra. The experimental gates copy values to the host and select in NumPy. The number of cold requests assumes simulated residency at width eight. Cache-Prior uses its own layout. The remaining rows use the same roster. None of these runs measures serving speed.

For a randomized rule we average loss and request counts over its three draws within each passage. Perplexity exponentiates the pooled negative log likelihood. KL is the mean divergence of next-token distributions from Original in nats. Agreement compares their most likely next tokens. Peak TV takes the maximum over all gates and draws. The projection here guarantees expected additive cost on fixed offers with no pathwise limit.

| Rule | Requests | PPL | KL | Agreement | Mean TV | Peak TV |
|---|---:|---:|---:|---:|---:|---:|
| Original | 588,493 | 4.731 | 0.0000 | 100.0% | 0.0000 | 0.000 |
| Parallel TV | 372,491 | 4.875 | 0.0985 | 88.7% | 0.1060 | 0.235 |
| Cache-Prior with reuse | 362,843 | 4.841 | 0.1026 | 88.8% | 0.1133 | 0.843 |
| Single offer | 366,528 | 4.883 | 0.0991 | 88.6% | 0.1059 | 0.611 |
| Cumulative | 366,129 | 4.953 | 0.1058 | 88.4% | 0.1119 | 0.702 |
| Cumulative squares | 366,727 | 4.919 | 0.1010 | 89.2% | 0.1068 | 0.663 |
| Deterministic threshold | 366,784 | 4.906 | 0.0991 | 89.2% | 0.1072 | 0.673 |
| Learned | 366,223 | 4.926 | 0.0890 | 89.3% | 0.0933 | 0.870 |
| Learned squares | 366,151 | 4.984 | 0.0870 | 89.5% | 0.0944 | 0.760 |
| Projected, systematic | 365,571.0 | 4.977 | 0.1065 | 88.2% | 0.1025 | 1.000 |
| Projected, independent | 365,432.0 | 4.964 | 0.1090 | 88.4% | 0.1025 | 1.000 |
| Projected squares, systematic | 366,628.7 | 4.960 | 0.0961 | 88.8% | 0.0995 | 0.806 |

The answer depends on the metric. Compared with Cumulative, Learned changes requests by +0.026% and lowers KL by 0.0168 nats (paired 95% interval 0.0115 to 0.0221). Its perplexity change of $-0.55\%$ has interval $[-2.34,1.41]\%$. Giving more weight to large omissions produces the best observed KL in this table and the highest perplexity. Matching the original distribution on average and predicting the observed words can favor different choices.

The linear systematic rule reaches TV one on at least one gate. Its perplexity exceeds Cache-Prior with reuse by 2.81% [1.19, 4.55] with 0.75% more requests. The latter comparison changes the roster too. Keeping the roster and fee fixed, systematic versus independent sampling changes perplexity by +0.28% [$-0.58$, 1.16]. Intervals resample paired passages 10,000 times conditional on the three seeds. They are marginal intervals for exploratory comparisons. During this sweep the graphics driver logged one compiled-variant footprint warning. All 288 runs returned finite losses and the 640 native layer checks passed.

A small additive regret or variance on one recorded layer cannot bound the probability assigned to a word downstream. The next layer receives a different input, and its gate may amplify a large local perturbation. Retain a pointwise mixture constraint when extreme substitutions matter. Use the learned prices to rank options inside that constraint only after checking the combination separately.

### How expensive can one realized route be?

A small expected loss does not protect an individual sequence. When the first offer $c$ is tiny, even the optimal eager strategy can buy with a small positive probability. A suffix of zeros then gives a realized ratio of $1/c$. We can instead impose a hard ceiling $B$ on **every realization** and solve for the best expected factor $R$ compatible with it. Both compare cost with $\min(1,s)$ for the same realized list of offers. The expected comparison assumes a fixed input. A pathwise comparison survives adaptive offers because it holds for every path of decisions and every input.

Normalize the purchase price to one. At most $w$ offers arrive, including absences. An ID that is still unpaid has incurred its full cumulative offer $s$ on that path. Buying now after seeing $c$ costs $1+s$ in total, without paying $c$ as well. Buying weakly dominates renting for $c\ge1$. To establish the optimum it suffices to construct a policy that buys by the time $s+c$ reaches one. A policy that follows advice may delay longer. The argument below proves sufficiency without assuming optimal policies follow this convention.

**Pathwise feasibility.** Set $L_0=1$ and $L_i=\min(1, B L_{i-1}-1)$. If there are $n$ remaining positions, the construction keeps every unpaid path at $s\le L_n$. When $B<2$ these are necessary bounds for $n\ge1$. A last offer of one requires $s\le B-1$. With more rows left, a new sum $y=s+c$ just above $L_{n-1}$ cannot leave an unpaid path. A purchase is legal only if $y\ge f(s)=(1+s)/B$ and $s\le B-1$. This gives $f(s)\le L_{n-1}$. The same conclusion holds if $s$ already exceeds $L_{n-1}$, by allowing an absent row. Conversely, one can rent below $f(s)$ and buy at or above it. For $B\ge2$ the $L_i$ are one and suffice. Starting from zero requires $B\ge r$, the deterministic optimum derived above. Indeed for $B<2$ the last check is $L_w=B^w(1-\sum_{i=1}^wB^{-i})\ge0$.

**Joint frontier.** With $n\ge1$ rows left let $j,m,h$ be nonnegative integers with $m\ge1$ and $j+m+h=n$. Define

$$
 x_j=\max(s,f^{\,j}(s)),\qquad F_{m,h}(x)=\left(1-\frac{L_h-x}{m}\right)^m .
$$

Here $f^{\,j}$ is repeated composition, including $f^0(s)=s$. Thus $0\le s\le x_j\le L_{n-j}\le L_h\le1$ for a maintained unpaid state. For $q>0$ impose the usual expected prefix bound, $s\le L_n$, and

$$
 A+1+q(x_j-s) \le R\big(1+x_j-F_{m,h}(x_j)\big)
 \qquad\text{for every }j,m,h.
 \tag{1}
$$

In the maintained region these tests characterize feasibility. At the start, write $u_j=\sum_{i=1}^j B^{-i}$. The smallest jointly achievable expected ratio is

$$
 R_w(B)=\left(1-\max_{j+m+h=w,\ m\ge1}
 \frac{F_{m,h}(u_j)}{1+u_j}\right)^{-1}.
 \tag{2}
$$

For $B\ge2$ it suffices to take $h=0$. The ratio for the expectation alone is recovered as $B$ grows. The [rational implementation](../luckyroute/capped_rounding.py) checks each inequality without floating-point tolerances.

**Why the inequalities are necessary.** A sequence of $j$ offers just below the legal buying thresholds forces rental up to $x_j$ in the limit. Use absences if the threshold is already below $s$. The expected rental debt is now $A+q(x_j-s)$. For any state with $m+h$ rows left, force a terminal test after $m$ offers.

* With $m=1$, an offer of one forces expected cost at least $A+1$. When $L_h<1$, an offer taking the sum just above $L_h$ forces a purchase on all surviving paths because otherwise the pathwise guarantee cannot hold for all $h$ further rows. Continue with zeros to test expected cost at that sum. Thus $A+1\le R L_h$.
* For larger $m$, starting from cumulative offers $x$, give $c=(L_h-x)/m$ and put $y=x+c$. Prefix stopping requires $(1-c)q'\ge A+1-Ry$. The induction hypothesis requires $A+1+cq'\le R(1+y-F_{m-1,h}(y))$. Eliminating $q'$ gives $A+1\le R(1+x-F_{m,h}(x))$, since $1-(L_h-y)/(m-1)=1-c$, so $(1-c)F_{m-1,h}(y)=F_{m,h}(x)$.

The argument compares fixed lists sharing a prefix, including all their zero-padded stopping versions. It never conditions a future offer on a random draw. Inequality (1) also holds with any $x$ between $s$ and $x_j$ in place of $x_j$. The $x=s$ endpoint follows by considering absences, or from the $j=0$ test with $m+j$ in place of $m$. The slack is concave in $x$, since $F_{m,h}$ is convex on this interval with $s,A,q$ held fixed.

**Why the inequalities suffice.** Put $y=s+c$. For $y\ge L_{n-1}$ buy with certainty whenever the offer is positive. This is legal since $f(s)\le L_{n-1}$, and (1) at $m=1,j=0$ pays for the expected cost. Below this level, if $y<f(s)$ or the ID is absent, keep $q'=q$. The prefix constraint persists since $q\le R$. Every subsequent forced sum is attainable by prepending this rental, so the old inequalities imply the new ones.

Otherwise take the smallest allowed survival $q'=\max(0,(A+1-Ry)/(1-c))$. The prefix bound gives $q'\le q$. Zero survival finishes this ID. For positive survival consider any future test with indices $j,m,h$ summing to $n-1$ and endpoint $x=y+\delta$. Since $f$ has slope $1/B\le1$, moving the forced increments before this offer gives $s+\delta\le x_j$. Use the old test with $j,m+1,h$ at $s+\delta$, together with $q\ge A+1-Rs$. This yields

$$
 (1+\delta)\left(1+s-\frac{A+1}{R}\right)
 \ge F_{m+1,h}(s+\delta)
 \ge (1-c)F_{m,h}(y+\delta).
$$

The second inequality is the arithmetic–geometric mean bound for one factor $1-c$ and $m$ equal factors. Writing $q'=(A+1-Ry)/(1-c)$ in the result gives $A+1+(c+\delta)q'\le R(1+y+\delta-F_{m,h}(y+\delta))$ for each future test. This completes the induction. At the origin $A=s=0$ and $q=1$, it yields (2). When $B\ge2$, moving unused rows from $h$ to $m$ can only increase $F$.

**Advice.** The same proof allows larger survival as long as every new inequality holds. For each future endpoint $x$ the left side becomes $A+1+(x-s)q'$, giving a linear upper bound. Intersect these with $q'\le q$ and the prefix lower bound. Project any fixed-prefix proposal onto the resulting interval on the rows where either action is allowed. A realized purchase still pays its full fee. The bounds apply per ID and sum over IDs for the additive objective, including with dependent rounding within each row.

For clarity, the implementation preserves the option to delay even when the offline optimum has saturated. With $n-1>0$ rows left after a decision and $y\ge1$, staying unpaid is possible only if $y\le B-1$ and $A+1+cq'\le R$. These tests also suffice because one can buy on the next appearance. On the last row one needs just $y\le B$ for rental, given the prefix constraint. For $y<1$ the implementation also permits delay at equality in $y=L_{n-1}$ if all the new tests pass. The implementation takes a purchase on offers $c\ge1$.

**Long horizons.** Fix $B\ge2$ and put $u=1/(B-1)$. The limit of (2) as $w$ grows is $1/(1-\exp(u-1)/(1+u))$. For an upper bound on the deficit, use $F_{m,0}(x)\le\exp(x-1)$ and the increase of $\exp(x-1)/(1+x)$ for $x\ge0$. Taking $j=\lfloor w/2\rfloor$ and $m=w-j$ approaches that bound. In particular $B=2$ loses the randomized improvement in the limit, whereas $B>2$ retains some improvement.

**Verification.** The [stopping tests](../tests/test_capped_rounding.py) solve independent linear programs. For each split $j$ they use the first $j$ offers $(1-10^{-7})B^{-i}$, distribute the remaining distance to one equally over the $w-j$ remaining positions and replace the last offer by one. A variable for each purchase date gives its unconditional probability. Every stopping prefix has an expected-cost constraint. Dates violating the realized limit have zero probability. A rental violation forces the remaining unpaid probability to zero. These finite inputs give lower bounds. For the tested widths and caps the strongest is within $3\cdot10^{-7}$ of (2). The exact claim follows from the proof above.

### Computing the frontier without a quadratic search

For any unpaid state, (1) requires at most $2n-1$ inequalities. For $1<B<2$ fix $m$ and vary $j$ with $h=n-m-j$. Put $a=1/(B-1)$ and $z=B^{-j}$. The forced endpoint is $x_j=a+(s-a)z$ because $s\le1<a$. The recurrence for $L$ gives $L_h=a-(a-1)B^{n-m}z$. Both quantities are affine in $z$. Thus the right side of (1) minus its left side is concave in $z$. Its minimum occurs at $j=0$ or $h=0$. This argument holds for each fixed $R$ and $q$. The case $B\ge2$ already has just $n$ tests.

**Tight ceilings.** For $r\le B\le2$, the answer has the closed form

$$ R_w(B)=1+\sum_{i=1}^{w-1}B^{-i}. $$

The witness has $w-1$ forced rentals followed by an offer of one. To verify that it dominates, take $w\ge2$, put $y=u_{w-1}$ and test (1) at the start with $R=1+y$. The split $(w-1,1,0)$ is tight. Only two families of endpoints remain.

* For $j=0$ we need $1-F\ge1/(1+y)$. If $m=1$ this reads $L_{w-1}(1+y)\ge1$. Putting $d=B^{1-w}$ and clearing positive factors gives $(1-d)(d-B(2-B))\ge0$, a consequence of $L_w\ge0$. For larger $m$, $L_{w-m}\ge u_m\ge1-2^{-m}$. When $w\ge3$, $1/(1+y)\le4/7$. At $m=2$, $1-F\ge1-(1-3/8)^2>4/7$. At $m\ge3$, $1-F\ge1-\exp(-7/8)>4/7$. The remaining case $w=m=2$ gives $1-F=3/4\ge1/(1+y)$.
* For $h=0$ put $x=u_{w-m}$, $D=1-x$ and $v=2^{1-m}$. Since $B^{m-w}\ge D$, we have $y=x+B^{m-w}u_{m-1}\ge1-Dv$. It suffices that $1-F\ge D(1+v-Dv)/(2-Dv)$. The right side is at most $D(1+v)/2$. For $m=2$ use $1-F=D(1-D/4)\ge3D/4$. For $m\ge3$ use $1-F\ge1-\exp(-D)\ge D(1-1/e)>5D/8$ when $D>0$. This leaves just the tight split.

At width eight and $B=2$ the exact expected factor is $255/128$, close to the deterministic value. A larger ceiling leaves more room to exploit randomization.

**Looser ceilings.** When $B>2$, the initial maximization needs only logarithmically many exact evaluations. Compare $j=0$ separately. On the real interval $1\le j\le w-1$, let $x=u_j$ and $m=w-j$. The log of the fraction in (2) is $g=\phi(x,m)-\log(1+x)$, where $\phi=m\log(1-(1-x)/m)$ is jointly concave as the perspective of the logarithm. Since $\phi_x\ge1$, $x''=-(\log B)x'$ and $x'/\log B=1/(B-1)-x\le x$, we obtain

$$g''\le x''(\phi_x-1/(1+x))+(x')^2/(1+x)^2 < 0.$$

Binary search with adjacent rational comparisons finds the maximizing integer. The [tests](../tests/test_capped_rounding.py) independently enumerate all integer splits, compare the exact ratios and verify the minimum slack on intermediate states.

**Relation to fixed-rate ski rental.** [Dinitz et al., Appendix F](https://arxiv.org/pdf/2308.05067) solve the zero-tail-probability constraint at a fixed daily rent. Their discrete parameter counts the number of rental days that pay for the purchase. Here $w$ counts the remaining verifier positions, and each position can have a different charge. The long-horizon expression above agrees with the limit of their Theorem 25 where its divisibility condition applies. We distinguish the finite variable-charge result and the state-dependent feasible intervals from that shared limit.

### The price of protecting every path

The [CPU comparison](../benchmarks/results/capped_replay.json) freezes the previously calibrated decision fee for the learned, projected rule. The same 1,024 sampled positions yield 69,022 positive-cost sequences, one per layer, block and cold ID. The first two columns describe a worst-case guarantee on arbitrary offers. The remaining columns are analytic quantities on the observed inputs. The last column is the expected number of ID sequences with a realized cost above four times their offline optimum at **any** prefix. A path is counted once. The batched calculation uses float64 and checks all supported payments to a tolerance of $10^{-10}$.

| Hard limit | Expected guarantee | Expected requests | Omitted mass | Expected cost / optimum | Largest supported prefix ratio | Above four |
|---|---:|---:|---:|---:|---:|---:|
| None | 1.52348 | 42,258.7 | 3,972.4 | 1.15414 | 14.29891 | 113.735 |
| 8 | 1.53625 | 41,879.2 | 4,020.6 | 1.15077 | 7.90213 | 54.977 |
| 4 | 1.58003 | 40,793.5 | 4,170.4 | 1.14209 | 3.99938 | 0 |
| 3 | 1.64055 | 39,907.0 | 4,304.5 | 1.13600 | 2.99991 | 0 |
| 2 | 1.99219 | 38,851.4 | 4,481.8 | 1.13021 | 1.99999 | 0 |

The table uses linear omission charges. At a limit of four the projected rule spends less on average here, although its expected worst-case guarantee is weaker. At the same price it also omits more weight. Squaring the charges amplifies the distinction between expectation and individual outcomes. The eager rule without a hard limit allows a ratio of 273.45 on a supported path. Projecting learned decisions without a hard limit reduces the largest supported ratio to 17.39. A limit of four eliminates an expected 314.34 trajectories above four, while expected omitted weight rises from 3,764.5 to 3,972.4.

These are worst *possible* payments on recorded trajectories, including very unlikely early purchases. They describe no quantile of the execution time. The pathwise result compares with an oracle evaluated on the same offers, even if earlier choices affected those offers. It does not compare against a rollout in which the oracle itself changes later activations.

### Parallelizing the deterministic table

The [experimental Metal kernel](../luckyroute/mass_advice_metal.py) implements the **unprojected deterministic** learned rule. It can separate the forecast and the decision because a feature counts earlier native appearances, including those where no purchase occurred. It cannot implement the randomized projection just by reusing those features.

One 32-lane group processes each position of a single stream, up to eight positions. Store two bitmaps per cold ID in one shared 32-bit word. A group sets bit $t$ at every native cold ID. After a barrier, mask out bit $t$ and higher positions, take the population count, and cap it at two. This determines the table cell together with position, rank and weight band. Set bit $8+t$ on a proposed purchase. A second barrier makes all proposals visible. The final test uses only proposal bits up to and including $t$. Earlier positions never read information from the unmasked future. The experiment uses positive native mass and enough residents to fill every shortlist.

A control computes the same proposals one position at a time. The [Metal check](../benchmarks/results/advice_dispatch.json) on an Apple M2 Ultra with MLX 0.32.5 covers 750 synthetic cases (3,300 positions) plus 1,040 position evaluations from recorded gates. Both kernels matched the CPU reference's ordered IDs. With those IDs fixed, weights matched the existing fused normalizer bit for bit. This comparison uses float32 arithmetic and covers the tested inputs. The quality experiment uses a NumPy policy with wider intermediates. Decisions at a fee threshold can differ.

The [timing comparison](../benchmarks/results/advice_dispatch_summary.json) interleaves both orders 15 times each per condition after three warm-ups. It uses widths one, four and eight, two powers, and two synchronization settings. Across 28,800 timed calls the direction varies. At width eight with one synchronization after 40 independent layers, the median paired difference (bitmap minus serial) is +0.022 microseconds for mass and +0.033 for squared mass. The interquartile ranges are [−0.827, +0.947] and [−2.663, +0.740] respectively. A reduction in barriers did not produce a clear host-time improvement. Neither variant is installed in serving.

## Change the coefficients after choosing the experts

The previous comparisons preserve the original mixing scores on the selected support and normalize them again. That choice deserves a control. In a different setting, [Ali et al.](https://arxiv.org/abs/2610.41366) hold a pruning mask fixed and isolate how the replacement operator and the trained scale affect quality. Here all rules retain the same total scale. We vary how they share it across a different set of experts at each position.

### Projection on a fixed support

Let $p$ be the normalized native mixture extended by zeros. Given the $k$ selected IDs $S$, let $u=\sum_{i\notin S}p_i$. Any probability vector $q$ on $S$ loses at least $u$ in total variation. It attains that lower bound if and only if $q_i\ge p_i$ for every $i\in S$. To minimize squared error too, set

$$
q_i^* = p_i+u/k\quad(i\in S),\qquad q_i^*=0\quad(i\notin S).
$$

Indeed, the increments on $S$ must sum to $u$. Their squared sum is at least $u^2/k$ by Cauchy–Schwarz, with equality only for uniform increments. This minimizer is nonnegative. For any comparison mixture $b$ on $S$, $b-q^*$ has zero sum and is orthogonal to $q^*-p$. Thus the saving in squared error is exactly $\|b-q^*\|_2^2$. The [implementation](../luckyroute/mixture_projection.py) also tests two minimum-TV alternatives. Both distribute $u$ in proportion to selected gate scores, either across all slots or only among nonnative substitutes. If no expert changes, the rules agree in real arithmetic.

This is a statement about coefficient error. Let $V$ have the expert outputs as columns. If, conditional on the gate and the support, $\mathbb{E}[V^\top V]=aI+b\mathbf{1}\mathbf{1}^\top$, the expected squared output error is $a\|q-p\|_2^2$ because the coefficient errors sum to zero. In a trained model the gate and expert outputs share their input, so conditional exchangeability is a strong assumption. Even a perfect local approximation can change later decisions.

### Choosing the support for this projection

Take a fixed logical roster of at least $k$ IDs. Minimize squared error plus a fee per cold choice in this row, subject to $\operatorname{TV}\le\tau$. Keep original residents. At any fixed number of omissions, replace the lowest-probability native cold IDs with unused residents. This minimizes both the sum of omitted squares and the total omitted mass. A replacement outside the native support has zero native probability, so we can use the highest selection keys to break ties. Equal native probabilities keep the earlier rank first.

With $u$ already omitted, dropping the next probability $v$ adds

$$
\Delta(v,u)=v^2+(2uv+v^2)/k.
$$

These increments are nondecreasing in the sorted order. Omit while $\Delta\le\lambda$ and $u+v\le\tau$. This solves the single-row problem. Following parallel proposals, restore original IDs already paid for in the prefix, displacing only nonnative residents. Restoration cannot raise either error for $q^*$. It preserves the union of cold IDs. A cold ID is charged once in a logical group exactly when the maximum of its proposal thresholds exceeds the fee. Use infinite threshold when the ceiling prevents omission. This yields the full demand curve for calibration in one pass. It applies to fixed inputs.

The row optimum gives a coarse but tight worst-case comparison. For a group of width $w$, sum the single-row optima. This upper-bounds the recovered cost because distinct IDs are charged once and restoration only helps. On the other hand, applying a hindsight group optimum independently to each row would pay at most $w$ times for each ID and keep the same losses. Thus our group cost is at most $w$ times the hindsight minimum. For tightness, repeat a row with a single cold expert whose omission is feasible and costs exactly the fee. With ties resolved toward omission the rule pays this loss $w$ times, while hindsight can buy once. The statement covers the squared objective with uniform increments, under the same per-row ceiling and roster.

### Calibration on recorded gate values

The [fixed protocol](../artifacts/projection_plan.json) targets 20,743 logical requests, the parallel TV rule's count on the pilot passage. It fixes a primary pair before evaluating new model outputs. At the original ceiling of 0.235078, 20,750 requests remain even at the largest useful fee. We report the seven-request excess. A looser ceiling of 0.30 and an unconstrained variant both match the pilot exactly. The ordinary gate control shares the selector but can exceed the projection ceiling.

[CPU replay](../benchmarks/results/projection_replay.json) on the second passage holds all 20,480 layer inputs fixed. The last two columns use the new coefficients. The gate column uses the original scores normalized on the same selected IDs.

| Selector | Requests | Mean squared error, gate | Mean squared error, uniform increments | Peak TV |
|---|---:|---:|---:|---:|
| Parallel TV | 21,579 | 0.01802 | 0.01411 | 0.2351 |
| Uniform penalty and recovery | 22,542 | 0.02099 | 0.01668 | 0.8816 |
| Squared error, original ceiling | 21,509 | 0.01810 | 0.01413 | 0.2351 |
| Squared error, ceiling 0.30 | 21,305 | 0.01712 | 0.01352 | 0.2998 |
| Squared error, no ceiling | 21,255 | 0.01706 | 0.01353 | 0.4074 |

Corresponding rows on the pilot and the second passage all satisfy the orthogonality identity within a numerical tolerance. Restricting the projection to $0.30$ costs 50 additional requests on the second passage compared with the unconstrained choice. It also removes the largest coefficient changes. This replay cannot establish that the model benefits.

### Comparing mixtures after recomputing the model

We then measure predictions on a fresh schedule of sixteen WikiText-2 test passages. Each policy receives 512 targets per passage, grouped logically by eight. The [measured outputs](../benchmarks/results/projection_summary.json) use 272 DeepSeek-V4.1 forward passes on the M2 Ultra with 640 native layer checks. Requests use simulated residency and Cache-Prior has its own roster. The arithmetic training probe plays no role in this experiment. Each selector sees its own earlier layers' outputs. Keeping the selection **rule** fixed across two runs does not hold the selected IDs fixed after those layers diverge.

Gate normalizes the scores on the selected IDs. Equal adds the same increment to every selected slot. Weighted divides the increment according to all selected scores. New allocates it to substitutes only. Uniform in the selector column refers to the mild uniform penalty, 0.185, with reuse. Parallel and Cache-Prior include prefix recovery. For the squared-error selector the number in the label limits the omitted native mass. Equal attains this minimum TV. Gate can exceed it after normalizing on the selected support. Uniform and Cache-Prior carry no TV constraint.

| Selector | Mixing | Requests | PPL | KL | Agreement | Mean TV | Peak TV |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Gate | 574,141 | 4.3187 | 0.0000 | 100.00% | 0.0000 | 0.0000 |
| Parallel | Gate | 359,642 | 4.4734 | 0.1053 | 89.06% | 0.1052 | 0.2351 |
| Parallel | Equal | 360,092 | 4.5253 | 0.1069 | 89.18% | 0.1051 | 0.2351 |
| Parallel | Weighted | 360,759 | 4.6004 | 0.1219 | 88.44% | 0.1052 | 0.2351 |
| Parallel | New | 360,053 | 4.4009 | 0.1143 | 89.14% | 0.1051 | 0.2351 |
| Cache-Prior | Gate | 350,287 | 4.5008 | 0.1078 | 89.58% | 0.1116 | 0.8323 |
| Cache-Prior | Equal | 348,791 | 4.4361 | 0.1066 | 89.44% | 0.1124 | 0.8370 |
| Cache-Prior | Weighted | 348,240 | 4.6046 | 0.1243 | 88.83% | 0.1138 | 0.8310 |
| Cache-Prior | New | 350,859 | 4.4250 | 0.1141 | 88.85% | 0.1111 | 0.8279 |
| Uniform | Gate | 356,363 | 4.4890 | 0.1185 | 88.73% | 0.1157 | 1.0000 |
| Uniform | Equal | 355,688 | 4.4815 | 0.1180 | 89.32% | 0.1164 | 1.0000 |
| Squared, 0.235078 | Gate | 359,966 | 4.4964 | 0.1093 | 89.27% | 0.1056 | 0.2948 |
| Squared, 0.235078 | Equal | 360,226 | 4.4822 | 0.1100 | 89.48% | 0.1055 | 0.2351 |
| Squared, 0.30 | Gate | 358,380 | 4.4473 | 0.1008 | 89.86% | 0.1028 | 0.3059 |
| Squared, 0.30 | Equal | 358,426 | 4.4329 | 0.1001 | 89.79% | 0.1023 | 0.3000 |
| Squared, no limit | Gate | 357,580 | 4.4496 | 0.0971 | 89.72% | 0.1026 | 0.4621 |
| Squared, no limit | Equal | 357,723 | 4.4708 | 0.0983 | 89.60% | 0.1026 | 0.4467 |

The preselected comparison uses the squared-error selector with a 0.30 ceiling. Replacing Gate with Equal changes PPL by **−0.32%** (paired 95% bootstrap interval −1.66% to +1.24%). The mean vocabulary KL change is −0.0006 (−0.0059 to +0.0046). Simulated requests change by +0.013%. The projected coefficients meet the cap while the ordinary gate control reaches 0.3059. The geometric guarantee survives the new scores. A reduction in language loss remains uncertain.

Two exploratory comparisons clarify why the distinction matters. For Parallel, assigning the increment only to substitutes reduces PPL by 1.62% (interval −2.73% to −0.43%) while **increasing** vocabulary KL by 0.0090 (0.0012 to 0.0193). Weighting the increment by the selected scores raises PPL by 2.84% (0.41% to 5.37%). The rules can all minimize TV on the same support. A held-out word can receive more probability while the rest of the distribution moves farther from the unmodified model. These intervals have no adjustment across the secondary comparisons. Keep the ordinary normalization as the default.

**Numerical check.** The raw maximum under Uniform with Equal on passages five and sixteen is 1.0000001192092896. When the supports are disjoint the missing probability is the sum of six separately rounded float32 probabilities. Normalizing the six scores $(7,18,10,11,6,8)$ and summing them in float32 reproduces this one-step overshoot on the test host. The [validator](../scripts/summarize_quality.py) accepts at most the next float32 value above one, preserves the observations and leaves the declared policy limits unchanged. The printed table rounds maxima to four decimals.

## Can a spare slot cover the next layer's misses?

Earlier evaluations reported recall at selected layer transitions. A useful prediction must satisfy two conditions. The expert must be absent from a cache that has already served previous blocks, and the transfer must finish before demand. [Bevy](https://arxiv.org/abs/2611.04794) studies how caching can reduce the precision of speculative transfers and exploits independent requests. [SpecPrefetch](https://arxiv.org/abs/2607.24787) learns predictors. Here the task is a single request with a fixed predictor budget. We test the first condition and give an optimistic bound for the second.

**Forecast.** For a width-eight block at layer $j$, apply the next gate to the current gate's input $x_j$. This uses the next gate's weights, bias, temperature, scoring function and first-token convention. Under the mixture ceiling the predictor also applies the same routing rule and fixed roster as the target. It sees neither $x_{j+1}$ nor the actual IDs at that layer. The cost includes one extra gate projection per transition and, for the bounded policy, an extra routing decision. Layer zero has no prediction. The [capture](../benchmarks/lookahead_quality.py) records only block demand, forecast membership, vote counts and a quantized margin per forecast expert. This is a side computation on teacher-forced inputs. No new transfer runs on the device.

**Staging.** Allocate $b\in\{1,3\}$ temporary weight slots shared across all layers in addition to the 7,040 persistent slots. Dispatch up to $b$ distinct **nonresident** IDs for exactly one target layer. Hold them outside the LFU cache, reuse a requested weight once and drop every unused weight. A served block changes LFU state exactly as it would under ordinary demand paging. Otherwise a bad guess could displace a resident and recursively inflate the budget. The prediction metadata and LFU state are extra, outside these weight-slot counts.

### Reserve wasted reads before dispatch

Let $U$ count ordinary demand misses so far, $H$ useful speculative reads, $W$ unused speculative reads and $R$ in-flight reservations. In units of equal-size experts, the sum of reads on demand and in advance is $U+W$ after settlement. At most $H$ demand transfers could finish early. We require

$$ W+R \le \lfloor \alpha U \rfloor. $$

Initially all counts are zero. Reserve at most $\min(b,\lfloor\alpha U\rfloor-W)$ items before each target. For $u$ observed misses, $r$ reserved reads and $h$ matches, add $u$ to $U$, $h$ to $H$ and $r-h$ to $W$, then release the reservation. This reduces the left side by $h$ and never decreases the right side. A canceled request pays for all reserved items with $u=h=0$. Induction gives the bound for every prefix, including adversarial shifts. No predicted hit earns credit. With $\alpha=0$ the policy abstains.

The [serialized API](../luckyroute/prefetch_budget.py) rejects a second pending reservation or a stale ticket. A failed validation leaves the ticket live for retry or cancellation. Calling code must remove residents first, settle every demand event including layer zero, and prevent duplicate transfers. Multiple request owners, incomplete transfers that trigger a second read, unequal sizes, bypass and early eviction would require different accounting.

### Decide which guesses deserve the budget

The [CPU replay](../scripts/replay_lookahead.py) starts each 512-target span from the same historical roster and empty prediction history. The router holds this roster fixed. The separate simulated cache admits all demands with decayed LFU. The first four spans fit the predictor and thresholds. The remaining twelve provide paired comparisons. The schedule starts at token offset 15,360 with stride 8,192 and shares no input or target positions with the other six DeepSeek-V4.1 schedules.

* **Recent** ranks experts by the number of target-layer blocks requesting them in the preceding 16 blocks.
* **Upstream** weights those votes by the similarity between the past and current preceding-layer demand sets. The weight is $ \lfloor 256 |A\cap B|/|A\cup B|\rfloor $. Both history rules skip zero votes.
* **Margin** ranks forecast experts by the maximum, over their predicted positions, of their key minus the sixth largest unmodified key. Round to hundredths and clip to $[-127,127]$ integer units. Break ties by vote count. The final tie in every ranking favors the smaller expert ID.
* **Probability** estimates the chance that a predicted nonresident ID will be needed. Cross ten margin bins (lower cut points in integer units $-10,-3,0,1,3,6,10,20,40$ after the first bin) with one, two or at least three votes. For each cell, pool hits $h$ and offers $n$ over target layers, then shrink each layer's estimate to $p=(h+1)/(n+2)$ using $(h_j+16p)/(n_j+16)$.
* **Selective** uses these probabilities to reserve credit for good predictions. Among the highest $b$ estimates per target, set a strict threshold at the $(1+\lfloor\alpha U_{\rm fit}\rfloor)$-th highest probability of an unused prediction on the fit spans. If there are fewer errors, omit the threshold. The threshold may fail under shift. The online reservation still enforces the limit at each target.
* **Foresight** sees the true misses and picks only successful transfers. It respects the same staging limit, lack of lead at layer zero and prefix budget. With no wasted guesses it has at least as much credit as any policy on the same demand stream. Its coverage is an upper bound.

For a same-size alternative, put all $b$ additional weight slots in the persistent cache, extending each layer's initial roster down its historical frequency ranking. Replay each layer at every extra capacity from zero to $b$. A small dynamic program over layers and slots minimizes summed LFU misses, first on the calibration spans, then separately with hindsight on the test spans. The second answer is an optimistic comparison for **fixed** additional allocations under that initialization and replacement rule. It permits no time-varying transfers of capacity. Neither comparison assigns a time value to an extra slot, a wrong read or an on-time prediction.

### The cost of predicting every transition

The [capture](../benchmarks/results/lookahead_quality.json) ran 32 teacher-forced forwards and 640 native gate checks. The following numbers come from [CPU cache replay](../benchmarks/results/lookahead_summary.json). The base has 83,081 demand misses for the original router and 63,261 for the mixture ceiling over the twelve evaluation spans. The ceiling changes the demand stream, so comparisons of prediction rules hold the router fixed.

Each entry is the percentage of base misses covered **if all matching transfers arrive on time**. Each run reserves at most 5% for unused transfers at every prefix. Brackets give marginal 95% bootstrap intervals over spans for Selective. The last two columns show Selective's actual extra reads as a percentage of base demand and the perfect-foresight upper bound on coverage.

| Router | Slots | Recent | Upstream | Margin | Probability | Selective | Extra | Foresight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1 | 0.18 | 0.27 | 12.70 | 12.41 | 17.39 [16.99, 17.77] | 4.80 | 29.76 |
| Original | 3 | 0.22 | 0.28 | 15.40 | 15.01 | 27.97 [27.18, 28.72] | 4.80 | 65.72 |
| Mixture ceiling | 1 | 0.19 | 0.31 | 11.94 | 11.27 | 18.31 [17.68, 18.82] | 4.73 | 36.38 |
| Mixture ceiling | 3 | 0.21 | 0.32 | 12.78 | 12.17 | 26.63 [25.18, 27.84] | 4.81 | 74.89 |

Previous demand predicts many weights already in the cache. After removing residents, neither history rule covers even 1% here. An extra gate projection is more informative. With three slots and no budget, raw margin would cover 40.95% and 46.28% but add 40.49% and 51.05% to read counts respectively. A hard budget alone can spend too much on early predictions. Filtering before reserving raises coverage relative to simply clipping Probability in all four settings. Relaxing the limit to 10% brings three-slot Selective coverage to 32.22% and 32.34%.

**Accounting for the gap.** For each predicted layer let $M$ be the true miss set and $G$ the offered nonresidents before ranking. Count in order $|M|$, $\min(b,|M|)$, $\min(b,|M\cap G|)$, hits among the first $b$ predictions, hits surviving the score cutoff and hits surviving reservation. Differences telescope. The [audit](../scripts/audit_lookahead.py) checks the totals against the independent replay records for each span. Overflow is charged separately at each transition. A free slot in another layer cannot recover that overflow.

| Selective, three slots | No lead | Overflow | Missing offers | Ranking | Score cutoff | Credit | Covered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 2,311 | 26,061 | 17,149 | 3,660 | 10,286 | 378 | 23,236 |
| Mixture ceiling | 1,389 | 14,307 | 15,498 | 2,924 | 10,874 | 1,422 | 16,847 |

**A follow-up predictor.** The [contextual lookup](../luckyroute/forecast_table.py) adds four margin cut points at 60, 80, 95 and 110, then three bits indicating membership in the initial roster, demand in the last 16 blocks and a forecast in the previous block. For each margin and vote bin, estimate the pooled rate with one pseudo-hit and one pseudo-miss. Shrink both the layer-only and context-only estimates to this rate with weight 16. Use their average with weight 16 to estimate the full cell. This takes 336 float32 values per target layer, excluding feature history.

On the [same captures](../benchmarks/results/lookahead_audit.json), replacing the lookup and fitting the cutoff in the same way buys 548 and 489 more matches for the mixture ceiling with one and three slots. The original router loses 204 and 248 matches. For one slot, requiring the estimated probability to exceed at least one half reduces wasted reads by 1,238 and 557 relative to Selective for the original and bounded routers. The change in matches is $-380$ and $+684$. A correct guess and a wasted read have equal weight in this last threshold calculation. Its net gain in matches minus wastes is positive in all twelve spans for both routers. This comparison reuses the evaluation inputs and needs replication.

**When would staging pay?** Suppose a timely hit saves a fraction $f$ of one exposed miss, each unused read costs one, and prediction and copying cost $C$ miss equivalents. Against the best fixed extra-slot allocation in hindsight with $P$ misses, staging wins only if $fH>U-P+W+C$. Three extra permanent slots save 138 and 129 misses. With $C=0$ the break-even fractions for three-slot Selective are 17.75% and 18.81%. The gate projection runs at every predicted transition, even when the decision is to abstain. The next implementation should measure $C$ and actual overlap first. This accounting does not establish a speedup.

### Did the additive model improve staging?

Matches rise across all four table rows while waste drops in three and rises by 57 in the last. These matches assume every correctly predicted read finishes in time, and the CPU replay observes neither deadlines nor speed.

The [scorer](../luckyroute/staging_score.py) shares 103 `float32` coefficients across all candidates, occupying 412 bytes per router excluding history and gate weights. Training fits four WikiText spans (each span has 512 target tokens) using summed logistic loss plus $2\|\theta\|_2^2$ on non-intercept weights. Features concatenate margin-vote (42), target layer (39), within-offer rank (5), offer count (8), context (8), and intercept (1). Within nonresident offers, rank orders by descending quantized margin, then descending votes, with ties broken by lower expert ID as a feature only. Actual dispatch orders by predicted probability, with within-offer rank capped at 5 and number of offers capped at 8.

[CPU replay](../scripts/replay_staging.py) and [results](../benchmarks/results/staging_development.json) evaluate performance with a fixed strict cutoff estimated from the same four training windows separately per ranking rule, router (Original and Mixture ceiling), and slot count, under a 5% prefix budget per span. H and W denote matched and wasted reads.

Secondary sweeps cover $[0, 1]$ with step $0.01$ and calibration-only cutoffs maximizing $H$, $0.5H-W$, or $0.25H-W$.

Twelve reused evaluation windows remain exploratory and assume timely overlap.

| Forecast score | Slots | Selective matches | Selective waste | Additive matches | Additive waste |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 14,446 | 3,990 | 14,641 | 3,955 |
| Original | 3 | 23,236 | 3,987 | 23,683 | 3,915 |
| Mixture ceiling | 1 | 11,580 | 2,992 | 12,612 | 2,986 |
| Mixture ceiling | 3 | 16,847 | 3,040 | 18,025 | 3,097 |

### Does an extra read always buy less?

Optimal expected matches need not be concave in starting credit even when offers are independent and equally likely. In this two-event counterexample, prior cumulative misses move exogenously from $U = 60$ to $U = 63$, with spent unused reads $W \in \{0, 1, 2, 3\}$ and initial headroom $h = \lfloor U/20 \rfloor - W \in \{0, 1, 2, 3\}$. At the first stage, three offers each have independent hit probability $0.35$, and actual misses always equal three per first stage after counting hits against demand and filling remaining slots with distinct non-offer expert IDs. Hits release reserved credit, misses consume credit, no credit accrues before the second stage, and the second stage offers one guaranteed hit. After staging $k \le h$ reads, remaining credit equals $h - k + X$ where $X$ is binomial hits, so second-stage dispatch probability is $1$ whenever $k < h$ even if all $k$ fail, and $1 - 0.65^k$ when $k = h$ with zero at $h = k = 0$. The exact objective is $F(h, k) = 0.35k + 1 - \mathbf{1}_{k=h} 0.65^k$ for $0 \le k \le h \le 3$, maximized at $k = h$ or $k = h - 1$ when $h > 0$.

| $h$ | $F(h,h-1)$ | $F(h,h)$ | Best $k$ | Best $H$ |
| --- | --- | --- | --- | --- |
| 0 | -- | 0 | 0 | 0 |
| 1 | 1 | 0.70 | 0 | 1 |
| 2 | 1.35 | 1.2775 | 1 | 1.35 |
| 3 | 1.70 | 1.775375 | 3 | 1.775375 |

Decreasing returns fail because $0.425375 > 0.35$.

For hindsight offline evaluation, the Bellman state tracks prior waste $W$ with tie-breaking by maximum $H$ then minimum $W$ since $U$ is exogenous, running in $O(T (b+1) (C+1))$ time over $T$ events, $b$ slots, and final cap $C$. Shortening a prefix that ends in a miss strictly reduces waste without losing hits, preserving score ties, as in [staging oracle](../luckyroute/staging_oracle.py).

### Staging pacing and sparse projection audit

This section documents CPU-replay staging audits across 12 WikiText-2 evaluation windows for two routing configurations, Original and Mixture ceiling. Both runs evaluate on the same post-hoc development windows without hardware execution or wall-time claims. Implementation and artifact references include [audit_staging.py](../scripts/audit_staging.py), [staging_oracle.py](../luckyroute/staging_oracle.py), [staging_pacing.py](../luckyroute/staging_pacing.py), [staging_layers.py](../luckyroute/staging_layers.py), [replay_staging_layers.py](../scripts/replay_staging_layers.py), [staging_audit.json](../benchmarks/results/staging_audit.json), and [staging_layers.json](../benchmarks/results/staging_layers.json).

| Budget audit | Slots | Target | Static H | Static W | Paced H | Paced W | Cut H | Open H | Skip H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 1 | 0 | 14,641 | 3,955 | 14,641 | 3,955 | 15,210 | 16,677 | 16,677 |
| Original | 3 | 24 | 23,683 | 3,915 | 23,864 | 3,939 | 24,027 | 33,975 | 34,008 |
| Mixture ceiling | 1 | 16 | 12,612 | 2,986 | 12,874 | 3,074 | 13,045 | 15,321 | 15,321 |
| Mixture ceiling | 3 | 12 | 18,025 | 3,097 | 18,545 | 3,057 | 19,098 | 29,205 | 29,492 |

Pacing computes credit headroom before applying the target via $h = \lfloor U/20 \rfloor - W$ using exogenous $U$. Threshold odds scale by $2^{\mathrm{clip}(1 - h/t, -1, 1)}$ when $t > 0$ and stay static when $t = 0$, with strict greater-than filtering. Dispatch reserves $\min(b, h, n_{\mathrm{eligible}})$ slots. Here $H$ denotes covered hits and $W$ denotes wasted reservations. Calibration over the first four spans selects target from $0, b, 2b, 4b, 8b, 16b$ by highest $H$, then fewest $W$, then smallest target.

Three nested oracle bounds frame the budget table. Static cut records hindsight maximum hits on static-filtered forecast prefixes that satisfy prefix credit, bounding static policies rather than paced ones. Open records hits on unthresholded top-$b$ prefixes. Skip allows a clairvoyant controller to skip any miss while respecting prior dispatch credit. Exact offline dynamic programming maximizes $H$ and breaks ties by minimizing $W$ through prior $W$, trimming trailing misses over state space $T$ by $b(C + 1)$ with oracle complexity $O(T (b+1) (C+1))$. At 3 slots, Original shifts by $+181$ hits and $+24$ waste, while Mixture ceiling shifts by $+520$ hits and $-40$ waste. These measurements do not establish transfer across corpora or guarantee wall-time speedups. A static-only ceiling can also fall below feedback in later windows because feedback expands offers.

### Sparse projection proof

Sparse projection holds orders fixed, keeps a common cutoff unchanged, and masks a fixed layer subset across all blocks. Assume exogenous credit accrual, identical cache state, hit outcomes, candidate order, and cutoff, with no action-dependent demand, feedback, or responsive cutoff. Model whole-layer masking by skipping entire layers. Start at $W' = W = 0$. Inductively across any prefix, maintain $d = W - W' \ge 0$. On a retained layer with $s$ eligible offers capped at $b$ and headroom $h = \lfloor U/20 \rfloor - W$, the reference run dispatches $k = \min(h, s)$ and the projected run dispatches $k' = \min(h + d, s)$, so $k \le k' \le k + d$, incurring at most $d$ extra failures and maintaining $W' \le W$ at the next event. On a skipped layer, $W'$ is unchanged. Retained full hits survive. Under an optional truncation extension $s' \le s$, $\min(k, s') \le k' \le k + d$ and hits are preserved only within that common prefix. By induction over all events, the invariant holds across every prefix.

Calibration sorts full-run hits by layer descending (smaller ID ties) and selects the smallest $K$ meeting 95% of calibration hits on the four calibration spans as a top-$K$ additive lower bound. 95% carries no new-window guarantee.



| Projection policy | Layers | Calls | Full H | Floor | Kept H | Kept W | First H | Last H | Spaced H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 32 | 24,576 | 23,683 | 22,626 | 22,804 | 3,782 | 16,504 | 22,337 | 19,664 |
| Mixture ceiling | 31 | 23,808 | 18,025 | 17,238 | 17,552 | 3,058 | 12,003 | 17,185 | 14,772 |

Both configurations use three additive slots with static full cutoff and 95% calibration hit retention across the first four windows. Calls report simulated projection totals of 24,576 for Original and 23,808 for Mixture ceiling out of 29,952 across all 12 evaluation windows. Evaluation hit retention reaches 96.3% on Original ($22,804 / 23,683$) and 97.4% on Mixture ceiling ($17,552 / 18,025$) on these post-hoc development windows. First, last, and evenly spaced controls show last-$K$ tracks calibration-certified retention closely (22,337 vs 22,804 on Original, 17,185 vs 17,552 on Mixture ceiling), while first-$K$ (16,504 and 12,003) and evenly spaced masks (19,664 and 14,772) drop substantially more hits and waste. Sorting by full-run hits maximizes the additive floor at fixed K, but extra dispatch makes realized hits a different objective.

### Do the forecasts transfer to mathematics and programming text?

This evaluation tests DeepSeek-V4.1 routing forecasts across four settings (two corpora by two routers) using disjoint suffixes of existing MATH-500 and MBPP+ groups, without new task completions. Each corpus uses 12 windows of 512 targets (513 tokens total) built by dropping the first 513 tokens per group, pairing unused tails, and taking non-overlapping 513-token slices. Live M2 Ultra teacher-forced capture runs 48 forwards (24 Original, 24 Mixture ceiling) with 960 native layer checks under oMLX 0.8.9. The seed digest identifies the requested file. Physical residency is unobserved. Separate CPU replay simulates LFU staging without transfers or timing.

Three slots and a 5% prior-demand waste cap were fixed. Each scoring rule and router used a cutoff calibrated on four WikiText-2 training windows. Primary comparisons subtract selective from additive for covered hits (H) and wasted reservations (W). Wins count windows with higher H out of twelve. We report descriptive, unadjusted percentile intervals on summed differences from 10,000 paired resamples. H rises in all four settings while W rises in three, with net differences under $0.5H-W$ of 267, 517, 129, and 984.5 in table order.

We consider pacing and layer masking separately. Pacing lowers aggregate W and raises aggregate H in all four settings versus static additive. Calls count simulated projections on retained layers. Floor counts full-run hits there. The masks retain over 96% of hits with fewer projections. See the [plan](../artifacts/staging_plan.json), [capture](../benchmarks/results/staging_quality.json), [summary](../benchmarks/results/staging_summary.json), [diagnostics](../benchmarks/results/staging_transfer.json), and [archive](../artifacts/staging.npz).

| New windows | Selective H | Selective W | Additive H | Additive W | ΔH [95%] | ΔW [95%] | Wins |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Math, Original | 16,369 | 3,375 | 16,927 | 3,387 | 558 [357, 765] | 12 [-18, 51] | 11 |
| Math, Mixture ceiling | 10,620 | 2,113 | 11,694 | 2,133 | 1,074 [854, 1,286] | 20 [3, 41] | 12 |
| Code, Original | 17,637 | 3,369 | 17,975 | 3,409 | 338 [165, 492] | 40 [11, 74] | 10 |
| Code, Mixture ceiling | 6,588 | 1,694 | 8,551 | 1,691 | 1,963 [1,661, 2,277] | -3 [-7, 1] | 12 |

| Transferred controls | Paced H | Paced W | Layers | Calls | Floor | Sparse H | Sparse W |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Math, Original | 17,251 | 3,357 | 32 | 24,576 | 16,220 | 16,378 | 3,350 |
| Math, Mixture ceiling | 12,116 | 2,125 | 31 | 23,808 | 11,139 | 11,419 | 2,119 |
| Code, Original | 17,983 | 3,297 | 32 | 24,576 | 17,302 | 17,480 | 3,360 |
| Code, Mixture ceiling | 9,496 | 1,634 | 31 | 23,808 | 8,117 | 8,378 | 1,685 |

### When is a projection worth its cost?

Following the sparse projection proof and the prefix reserve model, we evaluate a new optimization under a slot count of $3$, an additive forecast, and a $5\%$ prefix credit. Benefit per timely match is $f \in \{0.25, 0.50\}$, waste carries unit weight $1$, and the single-projection cost $c$ varies over $\{0, 0.01, 0.02, 0.05, 0.10, 0.20\}$ in demand-miss equivalents as a deliberately hypothetical sweep. We include only retained layers across all blocks, allowing each of the $39$ target layers independently to be disabled or governed by a stricter static threshold (strictly greater than $t$, where $t$ spans the common calibration threshold $t_0$, larger hundredths up to $0.99$, and $2/3$ or $0.8$ when larger). With unchanged forecast context, a target $j$ projection is still billed on abstention in every enabled block because previous votes remain relevant.

Training spans $r \in \{1, 2, 3, 4\}$ reset separately. For each layer $l$, an option contributes $h_{rl}$ (count of previously dispatched reference hits remaining in its shortened list), $e_{rl}$ (all failed candidates in the shortened list, including never-dispatched items), and $q_{rl}$ (projections), while $W_r$ denotes reference full-mask waste. Total hits satisfy $H \ge \sum_{r,l} h_{rl}$, and actual waste on each span satisfies $W_r' \le \min(W_r, \sum_l e_{rl})$. Writing $Q = \sum_{r,l} q_{rl}$ and $W' = \sum_r W_r'$, the objective obeys

$$J = fH - W' - cQ \ge B = f\sum_{r,l} h_{rl} - c\sum_{r,l} q_{rl} - \sum_{r=1}^{4} \min\!\left(W_r, \sum_l e_{rl}\right).$$

For each fixed option tuple $a$, the lower bound satisfies $B(a) \le J(a)$ by construction. Defining $K_l(a_l) = \sum_r (f h_{rl}(a_l) - c q_{rl}(a_l))$, we use $-\min(x, y) = \max(-x, -y)$ to give each calibration span its own branch mask in a $2^S$ enumeration ($16$ branches for $S = 4$ spans), evaluating exact integer hundredths and breaking ties by fewer projections then lexicographic option indices (off, $t_0$, then increasing thresholds). The exact optimizer in fee units is

$$\max_a B(a)=\max_{D\subseteq[S]}\left[-\sum_{r\notin D}W_r+\sum_l\max_{a_l}\left(K_l(a_l)-\sum_{r\in D}e_{rl}(a_l)\right)\right].$$

After sorting the options of each layer by call count, mask enumeration runs in $\mathcal{O}(2^S S L A)$ time across $S$ spans, $L$ layers, and $A$ options.

We apply the graph construction of [Kolmogorov and Zabih](https://pub.ista.ac.at/~vnk/papers/WHAT_ENERGIES.html). Order the threshold options from disabled to strictest to loosest so errors remain nondecreasing. After dominance pruning, backward arcs force the selected levels of each layer to form a prefix. Each span pays the smaller of its waste cap and its accumulated errors. Scaling by integers preserves both tie rules. Proofs appear in the [controller note](paper/online_controller.pdf).

For up to twelve spans, the solver `choose` evaluates batches of masks and uses unbounded integers when needed. The graph solver `choose_nested` accepts nested errors without that span limit. Across the archive, 24 fits agree. On [synthetic calibration](../benchmarks/results/staging_cut_times.json) via the [driver](../scripts/bench_staging_cut.py), median CPU solve times over six interleaved trials with 39 layers and 46 options are 10.13 ms for the cut and 0.26 ms for enumeration at four spans. With twelve spans the corresponding times are 19.20 and 44.67 ms. At 64 spans the cut takes 94.29 ms.

Calibration cost remains distinct from match quality and runtime speed.

A two-event pitfall prevents charging only retained previously dispatched misses. With one unit credit and two failed offers, removing the first event frees the second to fail, so soundness requires $e_{rl}$. This analysis makes no claims about hardware timing or out-of-sample optimality.

The table for [WikiText-2](../benchmarks/results/staging_utility.json) and [transfer](../benchmarks/results/staging_cross.json) reports $J(\text{layerwise}) - \max(0, J(\text{global}))$ across 12 evaluation spans in hypothetical miss equivalents, generated by [development replay](../scripts/replay_staging_utility.py) and [transfer replay](../scripts/replay_staging_cross.py) using the [solver](../luckyroute/staging_utility.py). The global baseline selects one cutoff across 4 WikiText-2 training spans to maximize $fH - W$ over all 39 layers with price $c$ charged on every projection, while the reference compares that choice against disabling projections in hindsight. Layerwise options trained on the same 4 spans beat the reference in 23 of 24 WikiText-2 settings and 31 of 48 transferred math and code settings, leaving 9 with negative total $J$ outright.

Each table column reports a delta relative to that router's own global-or-off comparator across 12 spans. Repeated price sweeps on the same 12 spans are dependent. The Mixture column lists the Mixture ceiling router over 12 price pairs, 2 routers, and 1 WikiText-2 or 2 transfer corpora on reused spans. At $f = 0.50$ and $c = 0.20$ on code, the gain reaches $+1223.30$ for Original and $-725.20$ for Mixture ceiling.

| Benefit | Cost | Wiki Original | Wiki Mixture | Math Original | Math Mixture | Code Original | Code Mixture |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 0.00 | 37.75 | 20.00 | 57.75 | 110.50 | 6.50 | 33.50 |
| 0.25 | 0.01 | 54.36 | 46.11 | 71.61 | 128.86 | 22.36 | 51.36 |
| 0.25 | 0.02 | 58.08 | 72.33 | 81.83 | 156.58 | 27.83 | 70.83 |
| 0.25 | 0.05 | 185.50 | 248.85 | 201.00 | 328.75 | 143.25 | -50.25 |
| 0.25 | 0.10 | 680.30 | 454.10 | 74.10 | -250.90 | 297.60 | -448.40 |
| 0.25 | 0.20 | 83.65 | 11.30 | -287.85 | -127.45 | -27.10 | -99.20 |
| 0.50 | 0.00 | -0.50 | 42.50 | -153.50 | 19.50 | -129.00 | 64.50 |
| 0.50 | 0.01 | 11.86 | 55.18 | -141.64 | 26.68 | -107.64 | 72.18 |
| 0.50 | 0.02 | 27.22 | 80.22 | -126.28 | 45.22 | -92.28 | 95.22 |
| 0.50 | 0.05 | 73.30 | 160.10 | -80.20 | 142.60 | -46.20 | 181.10 |
| 0.50 | 0.10 | 217.70 | 357.10 | 66.20 | 408.60 | 78.20 | 500.60 |
| 0.50 | 0.20 | 1,007.20 | 1,462.20 | 723.80 | -124.20 | 1,223.30 | -725.20 |

### How much can the policy lose before it stops?

Each span initializes $J=fH-W-cQ$ at zero with nonnegative $f,c$ and [guard](../luckyroute/staging_guard.py) allowance $R\ge0$. Before paying, the controller stops for the rest of the span whenever $R+J<c+1$, since a miss may then breach the floor. Waiting never increases $J$. Enabled layers still charge $c$ on abstention to preserve vote history, and candidate reservations use pre-charge $J$ plus prior demand $U$.

$$k=\min\!\left(n_{\mathrm{eligible}},\lfloor U/20\rfloor-W,\lfloor R+J-c\rfloor\right).$$

By induction, after charging we have $W+k\le\lfloor U/20\rfloor$ and $J-c\ge 1-R$. Settlement then satisfies $J'\ge J-c-k\ge -R$ even when every candidate misses. These values represent hypothetical prices with no hardware claims.

In [replay](../scripts/replay_staging_guard.py) [results](../benchmarks/results/staging_guard.json), Off leaves active policies unguarded. Totals, improved, and declined entries versus Off cover 24 Wiki and 48 transfer settings across 288 and 576 spans. Minimum prefixes include origin and charges, and $R=10$ transfer minimum shifts from -197.40 to -10 while negative spans shift from 107 to 116.

| Replay set | Limit | Negative totals | Negative spans | Stops | Worst prefix | Improved | Declined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wiki | Off | 0 | 11 | 0 | -28.55 | 0 | 0 |
| Wiki | 3 | 0 | 16 | 15 | -2.90 | 4 | 12 |
| Wiki | 10 | 0 | 11 | 2 | -8.90 | 2 | 0 |
| Wiki | 30 | 0 | 11 | 1 | -28.95 | 0 | 1 |
| Transfer | Off | 9 | 107 | 0 | -197.40 | 0 | 0 |
| Transfer | 3 | 5 | 133 | 132 | -2.93 | 12 | 11 |
| Transfer | 10 | 8 | 116 | 95 | -10.00 | 13 | 3 |
| Transfer | 30 | 8 | 111 | 51 | -30.00 | 10 | 1 |

### What if a single layer keeps losing?

CPU replay with frozen synthetic prices tracks $J_\ell = f H_\ell - W_\ell - c Q_\ell$ alongside local limit $L$ and global cap $R = 10$, reset each span. Before checking global guards, any layer with $L + J_\ell < c + 1$ retires for that span and stays skipped henceforth. On surviving layers, update $k \gets \min\{k, \lfloor L + J_\ell - c \rfloor\}$ using the prior cap $k$, never adding allowance. Even if all $k$ dispatches miss, $J_\ell-c-k\ge -L$ and $J-c-k\ge -R$. Demand accrues even on skipped layers, so the prior-demand cap remains valid.

| Layer guard | Local limit | Negative totals | Negative spans | Retired layers | Worst global prefix | Worst layer prefix | Improved | Declined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wiki | 2 | 2 | 17 | 869 | -7.00 | -2.00 | 0 | 24 |
| Wiki | 3 | 0 | 9 | 362 | -8.95 | -3.00 | 4 | 20 |
| Wiki | 5 | 0 | 10 | 112 | -8.85 | -5.00 | 17 | 6 |
| Wiki | 10 | 0 | 11 | 22 | -8.90 | -9.90 | 10 | 4 |
| Transfer | 2 | 6 | 100 | 4,191 | -10.00 | -2.00 | 9 | 39 |
| Transfer | 3 | 6 | 99 | 2,128 | -10.00 | -3.00 | 13 | 34 |
| Transfer | 5 | 7 | 107 | 723 | -9.90 | -5.00 | 26 | 21 |
| Transfer | 10 | 8 | 115 | 46 | -10.00 | -10.00 | 12 | 6 |

Each row covers 24 Wiki or 48 transfer price, router and corpus combinations over 12 spans. Each retirement counts one layer in one span. On transfer, $L = 2$ yields 6 negative totals, 100 negative spans, 4,191 retirements, and 39 lower-utility cells. With $L = 5$ we see 7 negative totals, 107 negative spans, 723 retirements, and 26 improvements, 21 declines, and 1 tie against $R = 10$ alone (8 negative cells, 116 negative spans). The transfer examples had already been inspected, so these comparisons are exploratory.

### Can demand history avoid unnecessary projections?

When a prompt needs few missing experts, even accurate forecasts may cost more than they save. The [Always](../luckyroute/staging_utility.py) policy projects on every enabled transition even when prefix credit runs out. We keep its layer thresholds fixed for each router and price, use three staging slots and retain the 5% prefix cap on wasted reads. We omit the separate loss guard. As above, $J=fH-W-cQ$ prices matches, wasted reads and projections in hypothetical miss equivalents.

The [gate](../luckyroute/staging_admission.py) estimates gross value per miss at layer $l$ using the four calibration spans on WikiText-2. Let $G_l=fH_l-W_l$ and let $D_l$ count ordinary target misses, including those served by a staged read. At block $t$ (counting from zero), sum those ordinary misses over the last $m=\min(t,w)$ completed blocks of this span to obtain $d$. Skip disabled layers and any transition with no prefix credit. For $c,D_l,m>0$, project only if $G_l d > c D_l m$. This requires estimated gross value per miss times recent misses per block to exceed the projection cost. Otherwise, when any factor is zero, project whenever credit permits. With $w=0$ only the credit check remains.

[CPU replay](../scripts/replay_staging_admission.py) scores forecasts twice offline with the same coefficients and picks the score array that matches the gate state. If the previous projection for this layer was skipped, we clear the previous-forecast bits. The observed demand history remains available. No live transfer times enter the calculation.

The [results](../benchmarks/results/staging_admission.json) table summarizes 24 Wiki settings and 48 Transfer settings across math and code with 12 spans each. Higher, tied and lower compare total $J$ with Always, as do the worst and best changes. Projections and hits pool counts over repeated price settings. The global comparison counts strict wins over the better of a single calibrated threshold and no projections.

| Projection gate | Prior blocks | Higher / tied / lower | Beats global or off | Negative totals | Negative spans | Projections saved | Change in hits | Worst change | Best change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wiki | Always | 0/24/0 | 23 | 0 | 11 | 0.00% | +0 | 0.00 | 0.00 |
| Wiki | 0 | 11/13/0 | 23 | 0 | 11 | 0.05% | +0 | 0.00 | 1.05 |
| Wiki | 1 | 7/4/13 | 13 | 0 | 2 | 20.00% | -39,102 | -551.89 | 148.90 |
| Wiki | 4 | 13/4/7 | 23 | 0 | 0 | 10.35% | -17,053 | -28.50 | 320.40 |
| Wiki | 8 | 17/4/3 | 23 | 0 | 0 | 8.14% | -12,734 | -0.54 | 335.10 |
| Wiki | 16 | 20/4/0 | 23 | 0 | 1 | 6.19% | -9,086 | 0.00 | 338.70 |
| Wiki | 64 | 18/4/2 | 23 | 0 | 6 | 0.60% | -760 | -1.07 | 45.75 |
| Transfer | Always | 0/48/0 | 31 | 9 | 107 | 0.00% | +0 | 0.00 | 0.00 |
| Transfer | 0 | 28/14/6 | 31 | 9 | 107 | 0.38% | +8 | -1.00 | 27.10 |
| Transfer | 1 | 23/4/21 | 32 | 0 | 24 | 29.44% | -74,135 | -605.92 | 1,057.00 |
| Transfer | 4 | 32/4/12 | 39 | 1 | 23 | 18.57% | -40,170 | -39.04 | 1,199.30 |
| Transfer | 8 | 37/4/7 | 39 | 1 | 25 | 15.81% | -32,836 | -9.30 | 1,203.80 |
| Transfer | 16 | 38/4/6 | 38 | 2 | 29 | 13.27% | -27,586 | -3.51 | 1,196.40 |
| Transfer | 64 | 36/4/8 | 36 | 4 | 53 | 7.41% | -15,285 | -9.05 | 1,132.90 |

With eight prior blocks, the gate records 37 wins, 4 ties, and 7 losses with one negative total versus nine for Always on transfer. It avoids 182,595 projections and 4,551 wasted reads at the expense of 32,836 matches. Sixteen blocks yield 38 wins with two negative totals. One block eliminates negative totals but gives up as much as 605.92 units relative to Always.

On code with the Mixture ceiling at $f=0.50$ and $c=0.20$, eight blocks give 2,930 fewer hits, 536 fewer wasted reads and 10,664 fewer projections. The change is $-0.50(2930)+536+0.20(10664)=1203.80$, moving $J$ from $-725.20$ to $478.60$. The gate assumes stable value per miss. The estimates are exploratory because we inspected the same traces before designing it.

#### Where does the gain come from?

This exploratory CPU replay changes one decision at a time with eight prior blocks. Each row compares total $J$ against the preceding step at the same prices, starting from Always. Mask computes every enabled forecast and keeps the previous forecast features but dispatches only on admitted steps. Erase clears prior forecast bits after a skip yet still pays for every projection. Skip removes that projection charge on skipped steps.

Limit adds a reserve $R = 10$ to Skip. It requires $J + R \ge c + 1$ before projecting. It limits the number of reads $k$ to $\lfloor J + R - c \rfloor$, subject to the three slots and the 5% waste cap. It charges $c$ even when $k=0$. Before any of these reads resolve, $J_{\text{pending}} = J - c - k$. If $h$ of the $k$ reads hit, $J_{\text{new}} = J_{\text{pending}} + (1 + f)h$. Because $f \ge 0$, induction keeps both balances at least $-R$. We record these minima for Skip and Limit.

| Admission control | Step | Higher / tied / lower | Negative totals | Worst pending | Worst resolved |
| --- | --- | --- | --- | --- | --- |
| Wiki | Mask | 1/4/19 | 2 | — | — |
| Wiki | Erase | 4/9/11 | 2 | — | — |
| Wiki | Skip | 20/4/0 | 0 | -4.55 | -3.00 |
| Wiki | Limit | 0/24/0 | 0 | -4.55 | -3.00 |
| Transfer | Mask | 0/8/40 | 11 | — | — |
| Transfer | Erase | 10/10/28 | 11 | — | — |
| Transfer | Skip | 40/8/0 | 1 | -44.90 | -42.60 |
| Transfer | Limit | 4/44/0 | 1 | -10.00 | -9.80 |

On transfer, reducing submissions alone (Mask) lowers utility in 40 settings and ties in eight. Avoiding projection charges (Skip) improves 40 settings relative to Erase. A scheduler must actually avoid the computation to claim these savings. For $Q_{\text{Always}}>0$ and a positive gain, the break-even overhead of checking the gate once per enabled transition is $(J_{\text{Skip}}-J_{\text{Always}})/Q_{\text{Always}}$ in wasted-read units. Limit improves four transfer settings without changing the other 44. The price scenarios reuse the same inputs.

## From replay to a serving experiment

Hypothetical CPU simulations across 20 combinations report a geometric mean of 1.477× over static baselines under archived assumptions, as detailed in the [controller note](paper/online_controller.pdf). Disabling tree routing lowers this to 1.452×, removing suffix matches drops it to 1.193×, and equalizing nominal hit rate, acceptance, and overlap yields 1.072×. The remaining cold-start ramp causes two cold-start losses, while removing it leaves adaptive width at 1.097×. Same-state scoring favors width. The [sensitivity check](../scripts/audit_unified_scenarios.py) shows how the modeled rates change along this sequence of ablations. It does not estimate hardware throughput.

The [online allocator](../luckyroute/_online_router.py) and [co-activation tracker](../luckyroute/_online_clique.py) remain independent prototypes. The depth and entropy features in the [calibration code](../luckyroute/_online_calibration.py) can initialize a heuristic. They do not identify a layer's downstream sensitivity. The [runtime hooks](../luckyroute/_omlx_clique.py) can score upstream support, pin prefetched IDs and change eviction order. Those changes affect the future cache. The isolation argument for a separate staging buffer no longer applies to them.

Before combining these prototypes, replay identical demand streams and vary one mechanism at a time. A high conditional activation probability can refer to an already resident expert. A singleton with smoothed score $1/(1+3)=0.25$ misses a threshold of $0.5$, but three such scores combined by noisy-OR give $1-0.75^3=0.578125$. The threshold alone does not prevent spurious transfers. Correlation between active experts further limits a probability interpretation. Synthetic topic changes are useful for this test but cannot measure token throughput.

The isolated adapter covers one greedy sequence with a fixed logical roster. Integration of a changing roster must coordinate the same steps with the server. Attach the private state to its request, preview layers in order, recover the accepted input length from the verifier, and commit KV state and logical decisions together. Count actual transfer attempts and discarded work outside this transaction. At a reset, isolation boundary or model change, discard the logical state. Branches require distinct tentative histories.

A serving comparison should include the incumbent, a frozen roster, accepted-position updates, prefetch alone and the combination. Preserve memory capacity including temporary slots. Counterbalance run order and repeat a cold and a warm start. Report first-token time, decode rate, correct completions per minute, accepted rows, actual request bytes and unused speculative bytes. Also report how often a correct forecast arrives late and the latency of the prediction path. A controller may progress only after the [paired local checks](RSI_ARCHITECTURE_SPEC.md) pass on an independent sample. The trace results alone cannot authorize a default change.

## Reproduction

Use Python with NumPy from the repository root. These commands read derived artifacts and run on CPU. The [paper checks](../scripts/reproduce_paper.sh) compare the full records with fresh output. Model remeasurement is a separate operation requiring local checkpoints.

```bash
python3 scripts/replay_transfer_stress.py
python3 scripts/replay_subset_priority.py
python3 scripts/replay_history.py
python3 scripts/replay_committed.py
python3 scripts/replay_tree_history.py
python3 scripts/audit_unified_scenarios.py
python3 scripts/audit_epochs.py
python3 scripts/audit_partition_effects.py
python3 scripts/replay_epoch_cache.py
python3 scripts/replay_cache_restore.py
python3 scripts/replay_strict_cache.py
python3 scripts/replay_marked_cache.py
python3 scripts/replay_rolling.py
python3 scripts/replay_pin_curve.py
python3 scripts/audit_pin_priority.py
python3 scripts/summarize_rolling.py
python3 scripts/summarize_partition_tasks.py
python3 scripts/summarize_pin_serving.py
python3 scripts/replay_interval_guard.py
python3 scripts/replay_eviction_forecast.py
python3 scripts/audit_eviction_intervals.py
python3 scripts/summarize_forecast_serving.py
python3 scripts/audit_rank_equivalence.py
python3 scripts/summarize_ranked_serving.py
python3 scripts/audit_rank_positions.py
python3 scripts/summarize_victim_order.py
python3 scripts/replay_rent.py
python3 scripts/summarize_substitutes.py --recorded-runtime
python3 scripts/replay_eviction_duration.py --fit
python3 scripts/replay_eviction_duration.py
python3 scripts/audit_savings.py
python3 scripts/replay_layer_quota.py
python3 scripts/replay_eviction_controls.py
python3 scripts/verify_replacement_tables.py
python3 scripts/replay_priced.py
python3 scripts/audit_priced_optimum.py
python3 scripts/audit_price_game.py
python3 scripts/audit_continuous_game.py
python3 scripts/replay_continuation.py
python3 scripts/summarize_continuation.py
python3 scripts/audit_paired_price.py
python3 scripts/replay_advice.py
python3 scripts/replay_mass_rounding.py
python3 scripts/replay_capped.py
python3 scripts/summarize_rounding.py
python3 scripts/replay_projection.py
python3 scripts/summarize_projection.py
python3 scripts/check_advice_metal.py
python3 scripts/replay_lookahead.py
python3 scripts/audit_lookahead.py
python3 scripts/replay_staging.py
python3 scripts/audit_staging.py
python3 scripts/replay_staging_layers.py
python3 scripts/summarize_staging.py
python3 scripts/audit_staging_transfer.py
python3 scripts/replay_staging_utility.py
python3 scripts/replay_staging_cross.py
python3 scripts/replay_staging_guard.py
python3 scripts/replay_staging_admission.py
```

The largest summaries are easier to inspect with `--out` and a new file path. The compact candidate archives include expert IDs and scores where an oracle needs them. They contain no prompt text or model weights. They are derived from public-corpus experiments and may still convey information about the source. Do not apply the same release procedure to private traffic.

### Remeasure on Apple Silicon

Use the [paper setup](paper/CAMERA_READY_CHECKLIST.md#rerun-a-live-experiment) for compatible dependencies, cached data, environment variables, and service checks between experiments. Keep the original calibration files in place. Set `CHECKPOINT` to the local DeepSeek-V4.1 model directory, `MODEL_ROOT` to its parent and `WIKI_TEST` to the raw test Arrow file. The examples use the serving environment's Python interpreter and write to a fresh directory. Run one experiment at a time.

```bash
RUN_DIR="$(mktemp -d)"
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_pin_metal.py --out "$RUN_DIR/pin_metal.json"
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_rolling_metal.py --out "$RUN_DIR/rolling_metal.json"
bash scripts/quiet_gpu_runner.sh -- python3 scripts/check_epoch_metal.py \
  --out "$RUN_DIR/epoch_metal.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/capture_epochs.py \
  --live --directory "$RUN_DIR" --model-dir "$MODEL_ROOT"
python3 scripts/audit_epochs.py --directory "$RUN_DIR" --out "$RUN_DIR/epochs_summary.json"
python3 scripts/audit_partition_effects.py --directory "$RUN_DIR" --out "$RUN_DIR/partition_effects.json"
python3 scripts/check_recovery_records.py --directory "$RUN_DIR"
python3 scripts/replay_pin_curve.py --directory "$RUN_DIR" --out "$RUN_DIR/pin_curve.json"
python3 scripts/replay_rolling.py --directory "$RUN_DIR" --out "$RUN_DIR/rolling_replay.json"
python3 scripts/replay_cache_restore.py --directory "$RUN_DIR" --out "$RUN_DIR/cache_restore.json"
python3 scripts/replay_epoch_cache.py --directory "$RUN_DIR" --out "$RUN_DIR/epoch_cache.json"
```

The [scored schedule protocol](paper/CAMERA_READY_CHECKLIST.md#controls-for-expert-order-suffixes-and-routing-cost) uses a separate GSM8K test Arrow file and the same logical roster. Its CPU check consumes the recorded cycle widths and response fingerprints.

The next commands exercise separate teacher-forced policies. The roster transfer command reuses the archived probe. To regenerate it, first run `transfer_quality.py` through the same wrapper with `--extract` and fresh `--counts`, `--mixtures` and `--out` paths. Supply the resulting counts to the comparison.

```bash
measure_quality() {
    local name="$1"
    shift
    bash scripts/quiet_gpu_runner.sh -- python3 -u "benchmarks/${name}_quality.py" \
      --live --model "$CHECKPOINT" --arrow "$WIKI_TEST" --out "$RUN_DIR/$name.json" "$@"
}
measure_quality transfer
measure_quality history --archive "$RUN_DIR/history_eval.npz"
measure_quality priced
measure_quality continuation --archive "$RUN_DIR/continuation_shortlists.npz"
python3 scripts/audit_pin_priority.py --directory "$RUN_DIR" --report "$RUN_DIR/continuation.json" --archive "$RUN_DIR/continuation_shortlists.npz" --out "$RUN_DIR/pin_priority.json"
measure_quality rounding
measure_quality projection
measure_quality rolling --archive "$RUN_DIR/rolling.npz"
python3 scripts/summarize_rolling.py --input "$RUN_DIR/rolling.json" --archive "$RUN_DIR/rolling.npz" --out "$RUN_DIR/rolling_summary.json"
measure_quality lookahead --archive "$RUN_DIR/lookahead.npz"
```

An evaluation report is complete only after the final span and all native checks. Compare ordered IDs, simulated demand and the paired statistics before attributing a difference to the policy. For new comparisons preserve the raw reports and use new file paths for derived summaries.

For physical protection set `GSM_TEST` to the GSM8K main test Arrow file. The check uses two independent pilot questions. Keep it separate from the 96 scored questions. The intervention requires the recorded oMLX slot interface. It aborts on incompatible loader counters, missing layers or other cache mutations between verification calls. The check compares server and model fingerprints to those of the earlier partition experiment.

```bash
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
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_forecast_serving.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/forecast_pilot.zip"
python3 scripts/summarize_forecast_serving.py --pilot --input "$RUN_DIR/forecast_pilot.zip"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_forecast_serving.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/forecast_serving.zip"
python3 scripts/summarize_forecast_serving.py --input "$RUN_DIR/forecast_serving.zip" \
  --out "$RUN_DIR/forecast_serving_summary.json"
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
python3 scripts/audit_ranked_identity.py --input "$RUN_DIR/ranked_serving.json" --out "$RUN_DIR/ranked_identity.json"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_victim_order.py \
  --live --pilot --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/priority_pilot.zip"
python3 scripts/summarize_victim_order.py --pilot --input "$RUN_DIR/priority_pilot.zip"
bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_victim_order.py \
  --live --model-dir "$MODEL_ROOT" --arrow "$GSM_TEST" --out "$RUN_DIR/victim_order.zip"
python3 scripts/summarize_victim_order.py --input "$RUN_DIR/victim_order.zip" \
  --out "$RUN_DIR/victim_order_summary.json"
python3 scripts/replay_rent.py --input "$RUN_DIR/victim_order.zip" --out "$RUN_DIR/rent_summary.json"
python3 scripts/replay_eviction_duration.py --fit --training "$RUN_DIR/pin_serving.zip" \
  --out "$RUN_DIR/duration_table.json"
python3 scripts/replay_eviction_duration.py --training "$RUN_DIR/pin_serving.zip" \
  --input "$RUN_DIR/forecast_serving.zip" --table "$RUN_DIR/duration_table.json" \
  --out "$RUN_DIR/eviction_duration.json"
python3 scripts/replay_layer_quota.py --fit --training "$RUN_DIR/pin_serving.zip" \
  --out "$RUN_DIR/layer_quota.json"
python3 scripts/replay_layer_quota.py --training "$RUN_DIR/pin_serving.zip" \
  --input "$RUN_DIR/forecast_serving.zip" --table "$RUN_DIR/layer_quota.json" \
  --out "$RUN_DIR/layer_quota_summary.json"
# New reference streams need their own proofs. Only the search requires SciPy >= 1.10.
python3 scripts/solve_savings.py --protection "$RUN_DIR/pin_serving.zip" \
  --forecast "$RUN_DIR/forecast_serving.zip" --certificate "$RUN_DIR/savings_certificate.json" \
  --out "$RUN_DIR/proposed_savings.json"
python3 scripts/audit_savings.py --protection "$RUN_DIR/pin_serving.zip" \
  --forecast "$RUN_DIR/forecast_serving.zip" --certificate "$RUN_DIR/savings_certificate.json" \
  --out "$RUN_DIR/savings_summary.json"
```

Use `--max-blocks 2` to shorten a window, then include `--resume` on subsequent runs with the same output path. The archive is replaced atomically after each completed arm passes its checks. For `scripts/bench_entry_replay.py`, strict resume checks that `--resume` matches whether `--out` already exists and validates manifest and partial group boundaries before appending remaining blocks.

### Entry, startup, and renewal workflows (prospective serving designs, no observations yet)

Fresh service comparisons on the prior runtime are blocked. Entry (including replay), startup, and renewal are prospective designs with no observations yet. Before any prospective serving command, run `python3 scripts/check_serving_runtime.py --model-dir "$CHECKPOINT"` CPU-only with the service interpreter and a single checkpoint path rather than a parent root. Same-protocol studies require the exact archived runtime (0.8.6 with local patches). Set `GSM_TRAIN` to the local GSM8K training Arrow file, `CHECKPOINT` to the local DeepSeek-V4.1 checkpoint directory. Keep derived artifacts within `$RUN_DIR`, use distinct pilot paths per arm-set, and run `--live` calls under `scripts/quiet_gpu_runner.sh`. Complete studies span 12, 4, 12, and 12 blocks for entry, entry replay, startup, and renewal. Pass `--resume` only on incomplete runs at the same output path. Entry replay persists full four-arm blocks atomically, while entry, startup, and renewal persist per-arm progress.

```bash
python3 scripts/check_serving_runtime.py --model-dir "$CHECKPOINT"

bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_entry.py \
  --live --pilot --model-dir "$CHECKPOINT" --arrow "$GSM_TRAIN" --max-blocks 1 \
  --out "$RUN_DIR/entry_pilot.json"
python3 scripts/summarize_entry.py --pilot --input "$RUN_DIR/entry_pilot.json" \
  --out "$RUN_DIR/entry_pilot_summary.json"

bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_entry_replay.py \
  --live --pilot --model-dir "$CHECKPOINT" --arrow "$GSM_TRAIN" --max-blocks 1 \
  --out "$RUN_DIR/entry_replay_pilot.json"
python3 scripts/summarize_entry_replay.py --pilot --input "$RUN_DIR/entry_replay_pilot.json" \
  --out "$RUN_DIR/entry_replay_pilot_summary.json"

bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_startup.py \
  --live --pilot --model-dir "$CHECKPOINT" --arrow "$GSM_TRAIN" --max-blocks 1 \
  --out "$RUN_DIR/startup_pilot.json"
python3 scripts/summarize_startup.py --pilot --input "$RUN_DIR/startup_pilot.json" \
  --out "$RUN_DIR/startup_pilot_summary.json"

bash scripts/quiet_gpu_runner.sh -- python3 -u scripts/bench_renewal.py \
  --live --pilot --model-dir "$CHECKPOINT" --arrow "$GSM_TRAIN" --max-blocks 1 \
  --out "$RUN_DIR/renewal_pilot.json"
python3 scripts/summarize_renewal.py --pilot --input "$RUN_DIR/renewal_pilot.json" \
  --out "$RUN_DIR/renewal_pilot_summary.json"

run_window() {
  local script="$1" out="$2" summary="$3" out_sum="$4" blocks="$5"
  shift 5
  bash scripts/quiet_gpu_runner.sh -- python3 -u "scripts/${script}" \
    --live --model-dir "$CHECKPOINT" --arrow "$GSM_TRAIN" --max-blocks "$blocks" \
    --out "$out" "$@"
  python3 "scripts/${summary}" --input "$out" --out "$out_sum"
}

run_window bench_entry.py "$RUN_DIR/entry_serving.json" summarize_entry.py "$RUN_DIR/entry_summary.json" 12
run_window bench_entry_replay.py "$RUN_DIR/entry_replay.json" summarize_entry_replay.py "$RUN_DIR/entry_replay_summary.json" 4
run_window bench_startup.py "$RUN_DIR/startup_serving.json" summarize_startup.py "$RUN_DIR/startup_summary.json" 12
run_window bench_renewal.py "$RUN_DIR/renewal_serving.json" summarize_renewal.py "$RUN_DIR/renewal_summary.json" 12
```

### Substitute text measurements

Archived 0.8.9 grouped mathematics and code teacher measurements are available without completion or serving inference. Use `python3 scripts/summarize_substitutes.py --recorded-runtime` on the pinned archive only, never on arbitrary user runs. The fresh `substitute_quality.py` command is valid only on a matching older baseline. Set `MATH_TEST` and `MBPP_TEST` to the local test Arrow files. See the [grouped text instructions](paper/CAMERA_READY_CHECKLIST.md#transferring-a-fixed-rule-to-mathematics-and-programming-text).

```bash
python3 scripts/summarize_substitutes.py --recorded-runtime \
  --out "$RUN_DIR/substitute_archived_summary.json"
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/substitute_quality.py \
  --live --math "$MATH_TEST" --code "$MBPP_TEST" --model "$CHECKPOINT" \
  --out "$RUN_DIR/substitute_quality.json"
python3 scripts/summarize_substitutes.py --input "$RUN_DIR/substitute_quality.json" \
  --out "$RUN_DIR/substitute_summary.json"
```

The optional suffix capture uses the existing plan and a matching oMLX 0.8.9 environment. Use fresh output paths for this separate teacher-forced experiment.

```bash
bash scripts/quiet_gpu_runner.sh -- python3 -u benchmarks/staging_quality.py --live --math "$MATH_TEST" --code "$MBPP_TEST" --model "$CHECKPOINT" --out "$RUN_DIR/staging_quality.json" --archive "$RUN_DIR/staging.npz"
python3 scripts/summarize_staging.py --report "$RUN_DIR/staging_quality.json" --archive "$RUN_DIR/staging.npz" --out "$RUN_DIR/staging_summary.json"
```
