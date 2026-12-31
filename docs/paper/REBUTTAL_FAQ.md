# Interpreting the LuckyRoute results

The [main paper](luckyroute_paper.pdf) studies the requests that can be shared during verification of an ordered draft. The [supplement](luckyroute_supplement.pdf) gives the protocols, controls and historical evidence. The [reproduction guide](CAMERA_READY_CHECKLIST.md) separates what can be checked with the artifacts from what needs a checkpoint.

## What can a verifier know about a future request?

At a given layer, a position may use resident weights and the cold IDs its own or earlier first-pass selections requested. A later request can shorten a physical wait if the implementation coalesces reads. Letting that request change an earlier choice creates a dependency on a token the verifier may discard. The two issues are separable. The full-visibility control in the paper intentionally allows that dependency.

The claim assumes the same prefix inputs, starting mask, block boundary, policy and tie order. It covers the routing rule inside one call. Earlier rejected work may still affect the physical cache. A new call can start a different block. The [committed-history implementation](../../luckyroute/committed_routing.py) carries state across calls on fixed gate inputs. The [verifier adapter](../../luckyroute/epoch_runtime.py) tests this idea with a frozen logical roster and a single greedy sequence.

## What happens if the server verifies shorter drafts?

[Four instrumented runs](../../benchmarks/results/epochs_summary.json) compare the normal draft schedule with a limit of one draft per invocation. Restarting eligibility each time changes all eight response digests. With groups of eight committed inputs, the short schedule uses 980 calls versus 666, yet the runs agree on all 69,120 retained layer decisions and all eight digests. The proof assumes the same ordered native and proposed lists. A different execution shape can change floating-point results before the router ever sees them.

Could the changes come entirely from different model inputs? In [CPU replay](../../benchmarks/results/partition_effects.json) we apply both sets of observed call boundaries to the same retained lists from the two matching runs. Reset changes 4,919 of 69,120 layer decisions. Even letting both schedules choose their boundaries in hindsight, subject only to each prompt’s observed number of calls and the two width limits, leaves at least 902 differences. This calculation excludes rejected work and subsequent changes in hidden state.

The [separate arithmetic comparison](../../benchmarks/results/partition_summary.json) tests 40 questions with fixed logical placement. Changing the draft limit preserves 14 of 40 response fingerprints under per-call resets and all 40 under committed grouping. Each rule has 38 pairs in which both responses stop naturally. The visible text matches in 24 of these pairs under per-call resets and in all 38 with committed groups. All 38 pairs agree on the parsed number under each rule. Committed grouping reproduces both truncated responses as well. Fingerprints test stability. They cannot establish token-ID equality, an accuracy gain or a latency improvement. With committed groups, shorter drafts increase expert lookups by 10.90% while reducing misses by 1.72%. These counters include the prompt.

## Is speculative decoding still lossless?

A router can select different experts without changing the checkpoint. Even a greedy decoder can then emit different tokens. For exact speculative sampling, draft verification and correction must target the same next-token distribution as the reference sampler. Holding the weights fixed alone gives no such result. The serving experiments use greedy generation.

## How much can better reranking save?

The answer depends on the constraint. On [fixed DeepSeek-V4.1 keys](../../benchmarks/results/verification_oracle.json) at width eight, prefix recovery uses 256,351 distinct cold requests. The offline optimum under a per-position floor on first-pass key score is 255,282. The causal rule that minimizes each position's new requests uses 255,303. Relaxing the floor or changing the eligible experts changes this problem.

The [mixture experiment](../../benchmarks/results/mixture_oracle.json) instead constrains the distribution of weights on experts. Crediting earlier purchases during admission reduces the union from 353,701 to 320,261 on the same frozen keys. These two experiments have different feasible sets. Neither count measures time.

Buying a proposal later [changes the selected list](../../benchmarks/results/deferred.json) in one of 40,960 blocks and leaves the total unchanged. We also checked [random priorities](../../benchmarks/results/online_cover.json) exactly. In 39 blocks a binary choice affects a later purchase. A priority change can save one in 20 cases or add one in 19. Choosing after seeing the suffix would reduce the total to 255,283. Sampling the priority before seeing it gives an expected 255,302.5. The latter is an expectation over permutations, while every actual count is integral.

## Why include the online bounds if the observed gap is tiny?

The certificate explains the small observed gap. It does not constrain other proposal streams. Our reduction to [online integer covering](https://doi.org/10.1287/moor.2014.0652) and the reverse encoding of [online set cover](https://arxiv.org/abs/2609.20610) separate deterministic from randomized worst cases. On a synthetic sequence with 192 alternatives, a fixed random order over the surviving candidates attains the minimax expected cost of about 7.84, compared with the greedy rule's 194 on its worst deletion order. This assumes a sequence fixed independently of the draws. It gives no live benefit estimate for an eight-position verifier whose later gate inputs depend on its choices.

## Why can a local improvement hurt the model?

The selection key includes the expert bias. Mixing uses the original gate scores. Both can disagree with the contribution of a particular expert's output. A ceiling on total variation bounds the change in one layer's mixture given a bound on the diameter of those outputs. The router does not know that diameter. Changed activations also become new inputs at later layers.

On the [third teacher-forced schedule](../../benchmarks/results/quality_summary.json), sequential admission reduced simulated requests by 9.30% relative to parallel admission at the same ceiling and increased perplexity by 2.17%. A smaller request count and better language modeling are separate outcomes.

## Do substitute controls change teacher-forced perplexity?

On 0.8.9 teacher-forced MATH-500 and MBPP+ controls on M2 Ultra with simulated residency, the [substitute summary](../../benchmarks/results/substitute_summary.json) reports −2.37% and −1.49% relative perplexity across 24 groups of 512 targets each, still above Original.

## How strong are the baselines?

The study includes original routing, a **uniform** penalty with and without prefix recovery, layer-specific proposals, two admission rules and adaptations of Max Rank and Cache-Prior from [Cache-Conditional Experts](https://arxiv.org/abs/2412.00099). The last two use the same source layouts and DeepSeek-V4.1 selection keys. We calibrate on a pilot, then report the actual costs on new inputs. Pilot matching cannot guarantee equal test cost.

MoE-Spec and AcceptMoE also address the cost of verification. The full-visibility control changes only the availability of later requests in a linear block. It does not reproduce their tree policies. Placement, training, prefetching and eviction can change the workload seen by these rules.

## Does the method transfer across checkpoints and hardware?

Separate [model forwards](../../benchmarks/results/family_quality_summary.json) exercise Qwen4-35B-A3B, NemoChonk-Nano-95B and GLM-5.3-Flash. The checkpoints differ in how they form and normalize gate scores. Compare paired changes within each checkpoint. Their absolute perplexities are on different tokenizations. These experiments hold logical residency fixed.

The controlled serving study uses DeepSeek-V4.1 on an Apple M2 Ultra. The appendix separates older runs on another host. Neither demonstrates that a transfer policy improves a new host. The [cross-device proposal](../RSI_ARCHITECTURE_SPEC.md) needs local acceptance and rollback tests.

## Why report assignments, unions and server counters separately?

Four positions selecting the same absent expert produce four cold assignments but one distinct request in a block. The next block can need another load under a fixed mask. A physical cache may keep that expert, evict it before the next use or prefetch it. In [history replay](../../benchmarks/results/history_summary.json), a more responsive mask reduced its own miss count while increasing mandatory LFU loads. The masks, replacement rules and demand stream all matter.

Server counters include prompt processing. The storage system can satisfy some reads from the operating system's cache. A requested byte is not necessarily a byte read from the SSD. Rate comparisons also depend on accepted draft lengths, output lengths and host load.

## What do the serving comparisons establish?

The [repeated-prompt study](../../benchmarks/results/routing_state_summary.json) measures rates and checks stream digests under two orders. Every request reached its cap without producing a visible answer. Each policy reproduced its eight reasoning streams under order reversal. No two policies matched on the same prompt. The paired server rate for Uniform + reuse is 2.07 times Original and 1.028 times Uniform alone. The latter interval runs from 0.971 to 1.090. The mean client rate changes from 17.49 to 17.89 tokens/s in that comparison. Neither rate measures how many tasks succeed.

The arithmetic studies score a final numeric answer, count truncations as errors and divide total correct answers by total request time. On the [128-question screen](../../benchmarks/results/numeric_summary.json), Uniform + reuse and Original both answer 121 correctly. They disagree on four verdicts. Uniform alone answers 123 correctly. Both answers lost by adding reuse hit the cap. The paired accuracy interval for adding reuse is −6.20 to +3.23 percentage points, which permits changes in either direction.

The [independent order plan](../../artifacts/counterbalanced_plan.json) fixes the additional questions, the primary comparison and the six policy orders before scoring. Its randomization test conditions on the slot occupied by the unmodified baseline. It assumes that exchanging the two other policies under the sharp null would affect neither their own slot outcomes nor later ones.

## Does reuse raise the rate of correct answers?

The [288-question arithmetic trial](../../benchmarks/results/counterbalanced_summary.json) gives 3.84 correct answers per minute for Original, 5.57 for Uniform and 5.46 for Uniform with reuse. Adding reuse changes this rate by −0.11, with a paired group interval of −0.37 to +0.13. One answer becomes correct and six cease to be correct. In each case the other run hits the 448-token cap. This distinction matters because a decoder can be fast and still time out on a long answer.

Original timed runs on 164 HumanEval tasks record 1.96, 3.10 and 3.13 correct tasks per minute with 153, 150 and 151 passes. Adding reuse shifts the rate by +0.03 with a paired interval of [−0.13, +0.19] under the same local original tests, without stronger regrading because the original timed code is absent.

Exact [score sensitivity](../../benchmarks/results/score_sensitivity.json) holds times fixed and evaluates hypothetical flips across distinct cuts and identical digests, requiring 6, 2 and 5 minimal flips respectively. These counts are conditional only and do not establish an empirical accuracy shift.

On [192 further questions](../../benchmarks/results/prior_summary.json), we keep a logical roster fixed and use a gate based on Cache-Prior. Committed reuse changes correct answers per minute from 4.48 to 4.59. Its paired interval for the difference is −0.08 to +0.25. Of 180 pairs that stop naturally, only 46 match on the complete response fingerprint, yet all 180 agree on the number. We cannot compare absolute rates across these trials to isolate a difference between the two first passes. They use different questions and different residency information.

The [rate analysis](../../benchmarks/results/task_rates.json) separates changes in response length, time to first text, remaining time per token and correctness. These are accounting terms. Each depends on what the decoder generates. The primary rate contrasts in arithmetic, code generation and the Cache-Prior trial all include zero in their paired 95% intervals. The retrospective Holm correction across their three randomization tests gives adjusted probabilities of 0.889, 0.889 and 0.778 respectively. These results leave both small gains and regressions plausible.

## Can historical results be combined with these trials?

The historical studies differ in checkpoint builds, slot counts, sampling and scoring. The [audit](../../benchmarks/results/paper_audit.json) reconstructs paired outcomes where records permit. For example, on 468 DeepSeek-V4.1 items the candidate wins six and loses eight relative to its baseline. With 14 discordances there is little information about small accuracy differences. A failure to detect a difference cannot establish quality equivalence.
