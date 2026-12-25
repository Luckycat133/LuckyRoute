# Camera-Ready Consistency Audit — LuckyRoute

**Audited (read-only):** `docs/paper/luckyroute_paper.tex`, `docs/paper/related_work.tex`, `docs/paper/appendix.tex`, `docs/paper/references.bib`
**Owned output (only file I may write):** `docs/paper/CAMERA_READY_CHECKLIST.md`
**No `.tex` or `.bib` file was modified.** No TeX engine is installed locally, so compilation-readiness is a static scan; compile with pdfLaTeX before submission.

---

## 1. Notation Consistency — Main Text vs Appendix

| Symbol | Main text (`luckyroute_paper.tex`) | Appendix (`appendix.tex`) | Status | Action |
|--------|-----------------------------------|---------------------------|--------|--------|
| Layer index | `L`, `C_L`, `K_L`, `\delta_L`, `\sum_{L=0}^{N-1}` — L87, L89–92, L97–99, L113–115 | `\ell`, `C_\ell`, `K_\ell`, `\delta_\ell`, `\sum_{\ell=1}^{L}` — L15–19, L22, L27, L32–42, L74–94 | **MISMATCH** | Unify to one index (`\ell` preferred in appendix; main text uses `L`). |
| top-k width | uppercase `K`: rank `k \in {0,…,K-1}` (L102), `I \in N^{n_b \times K}` (L114), "top-$K$" (L115) | lowercase `k`: "top-$k$", `\operatorname{TopK}_k` — L413–414, L289–290 | **MISMATCH** | Pick `k` (appendix) or `K` consistently; appendix L413 already uses `n_e`/`k`. |
| Expert count | `E`: `R_L \subseteq {0,…,E-1}`, `{u_e}_{e=0}^{E-1}` (L97), `s_L \in R^{n_b \times E}` (L113) | `n_e`: "$n_e$ experts", `PER = \lceil n_e/32\rceil`, `picked[n_e]` — L413–414, L426–428, L448 | **MISMATCH** | Unify `E` vs `n_e`. |
| Cold penalty | `p_L(e)` is the penalty fn (L99–101); base penalty `\delta_L`; position scale `\gamma_b = \gamma_0 + \beta b` (`\gamma_0=0.85`, L106) | `p_b = p_0 + \beta b` is position scale (`p_0=0.85`, `\beta=0.15`, L266–269); penalty `\delta_L \cdot p_b` (L277) | **MISMATCH / name collision** | `p_L(e)` (main) vs `p_b` (appendix) reuse `p` for different things; anchor is `\gamma_0` (main) vs `p_0` (appendix). Unify names (e.g. `\gamma_0`/`\gamma_b` everywhere) and note `\beta=0.15` in main text. |
| KL exponent | `\hat{\gamma}=2.361`, `K(s)=3.093 s^{2.361}`, `R^2=0.9989` — L39, L79, L99 | `\hat{\gamma}=2.361`, `\hat{a}=3.0930`, `R^2=0.9989` — L124–131 | **CONSISTENT** | No change. |

**Line numbers to unify before submission:** `luckyroute_paper.tex` L87, L89–92, L97–99, L102, L106, L113–115; `appendix.tex` L15–19, L22, L27, L32–42, L74–94, L266–269, L277, L289–290, L413–414, L426–428, L448.

---

## 2. Numeric Consistency — Abstract, Tables 1–6, Related Work, Appendix

| Value | Abstract / Body | Tables 1–6 | Related work | Appendix | Conflict? |
|-------|----------------|------------|--------------|----------|-----------|
| KL depth decay DeepSeek | `238×` (L39), `L01:0.0761` vs `L39:0.00032` (L39, L73) | Tab depth_decay `238×` (L65); Tab gen `238×` (L241) | "238× depth-tapered" (related_work L12) | `~238×` (L153) | No |
| KL depth decay Qwen4 | `35.2×` (1,024 tok); `98.5×` (256 probe) (L39) | Tab gen `35.2×` ext-1024 (L242); `98.5×` 256 probe (L243); depth_decay `98.47×` (L67) | — | — | No (`98.47≈98.5`) |
| KL depth decay Mistral | `108.9×` at `r=0.72` (L39, L73) | Tab depth_decay `108.86×` (L68); Tab gen `108.9×` (L245) | — | — | No |
| Margin p50 DeepSeek | `0.196` (L18, L39, L51) | Tab depth_decay `0.196` (L65) | — | — | No |
| KL fit sweep points | `s ∈ {0.215, 0.296, 0.354}` (L39) | `K(s)=3.093 s^{2.361}` (L39, L79) | — | `d ∈ {0.20, 0.40, 0.70}` (L112), `\hat{a}=3.0930` (L128) | **CONFLICT** — same reported fit `3.093 s^{2.361} (R²=0.9989)` cited with two different sweep point sets. Unify sweep points. |
| KL fit coefficient/exponent | `3.093`, `2.361`, `R²=0.9989` (L39, L79, L99) | — | — | `\hat{a}=3.0930`, `\hat{\gamma}=2.361`, `R²=0.9989` (L124–131) | No (3.093 ≈ 3.0930) |
| Anti-circularity gap | `0.18%` (`0.2832` vs `0.2827`; shallow 0.0739; S/M/D 223/194/160 vs 224/194/159) (L40) | — | — | Same (L236–242) | No |
| Slot budget | `\sum C_L = 7,680 = 128.87 GiB` (L93) | — | — | `C_tot = 7680` (L44); box `112 ≤ C ≤ 384` (L86) | No |
| Head-2 size | `28.53 MB (5120→64→E)` (L42, L141, L527 via appendix) | `74.60%` F1 (Tab gen L241) | `28.53 MB` (related_work L3) | `28.53 MB` (L527) | **MINOR** — L133 says `28.5 MB (5120→64→NE)`: `28.5` vs `28.53`, `NE` vs `E`. Unify to `28.53 MB`, `→E`. |
| Head-2 F1 DeepSeek | `74.60%` (L42, L133) | Tab gen `74.6%` (L241) | `74.60%` (related_work L9) | — | No |
| Head-2 gains Qwen4 | `+4.6% to +16.3%`, 5/6 transitions (L42) | Tab gen `5/6 +4.6–16.3%` (L242); `L00→L01 +1.6%` (L243) | — | — | No |
| Mistral gains | `+9.56%` L14→L15 `r=0.48`; `+9.7%/+5.0%` (L77, L133) | Tab gen `+9.6%` (L244); `+9.7%/+5.0%` (L245) | — | — | No (`9.56≈9.6`) |
| Qwen4 shallow/deep ratio | — | depth_decay `7.53×` (L67); Tab gen ext-1024 `5.1×` (L242) | — | — | **AMBIGUITY** — different splits (probe vs ext-1024) not labeled; clarify so readers don't treat 7.53× vs 5.1× as a contradiction. |
| Throughput 20-task | `20.73 → 53.38` (`2.58×`) (L23, L315); Table 2: off `20.73`, taper_fast_bu_rp `53.38` (L181, L184) | Table 2 (L181–184) | — | — | No |
| SSD reads | `13.8× (1,401.4 → 101.8 GB)` (L23, L315) | Table 2 `1401.35 → 101.82` (L181, L184) | — | — | No (rounding) |
| Long-decode | `2.56× (21.07s → 8.22s, 15.0 → 38.0 tok/s)` (L23, L315) | Table 2 `15.0 → 38.0` (L181, L184) | — | — | **MINOR** — time ratio `21.07/8.22 = 2.563×` vs throughput ratio `38.0/15.0 = 2.533×`. Rounding; verify one canonical figure. |
| E10 / E11 joint | E10 `55.9` (`99.3% hit, 8.4 GB`); E11 `60.2` (`6.04 tok/cycle`) (L23); Tab joint E10 `55.9`, E11 `60.2` (L202–203) | Table 3 (L201–203): E8 `48.8`, E10 `55.9`, E11 `60.2` (18k tok/s col) | — | Appendix registry: E8=`taper_fast_bu_rp`, E10=`joint_fast_v2`, E11=`joint_turbo_v2` (L610–618) | **CONFLICT/AMBIGUITY** — (a) abstract `E10 8.4 GB` undefined vs Table 3 E10 `10-req SSD GB = 104.4` (L202): clarify what `8.4 GB` denotes. (b) Appendix maps E8=`taper_fast_bu_rp`, but Table 3 E8=`48.8` (18k tok/s) while Table 2 taper_fast_bu_rp=`53.38` (20-task mean tok/s) — different metrics; clarify labeling so `48.8` vs `53.38` isn't read as an error. |
| E10/E11 SSD miss cut | `75.8%–79.1% vs E8` (L23) | Table 3 `-75.8%` (E10), `-79.1%` (E11) (L202–203) | — | — | No |
| Wall-clock v1→v2 | `-20.1% to -29.1%` (L212) | Table 4: `62.4→49.9` (-20.0%), `26.6→18.9` (-28.9%), `31.6→23.5` (-25.6%) (L222–224) | — | — | **MINOR** — text range `-20.1 to -29.1` vs table `-20.0 to -28.9`. Rounding; align. |
| FX rate | `1 USD ≈ ¥7.20 CNY` (L257) | Table 6 conversions (L263–271) | — | — | Spot-check: `$0.02×7.20=¥0.144≈¥0.14` ✓; `$0.21×7.20=¥1.512≈¥1.51` ✓; `$1.10×7.20=¥7.92` ✓. No conflict. |
| `max_tokens` diagnostic | `max_tokens=420` (3/5–4/5 passed) (L297) | Table 5 placeholder (L288) | — | — | No (placeholder) |

**Confirmed conflicts to fix:** (i) KL sweep point sets `{0.215,0.296,0.354}` vs `{0.20,0.40,0.70}`; (ii) Head-2 `28.5` vs `28.53 MB` and `NE` vs `E`; (iii) abstract `E10 8.4 GB` undefined vs Table 3 `104.4 GB`; (iv) E8 profile/metric mapping (`48.8` vs `53.38`). Minor: wall-clock range, 2.56× vs 2.53×, Qwen4 sh/dp labeling.

---

## 3. LaTeX Compilation Readiness (static scan; no engine installed)

### P1 — Must fix before submission
- **`\yen` is undefined.** Used at L257 (`\yen7.20`), L263–271 (`\yen0.09–0.14`, `\yen1.22–1.66`, `\yen5.74–7.73`, `\yen0.80`, `\yen2.80`, `\yen8.00`, `\yen2.00`, `\yen28.00`). Preamble (L1–8) loads `amsmath, amssymb, amsthm, booktabs, graphicx, algorithm, algorithmic, hyperref, xcolor` — none defines `\yen`. This is a hard "Undefined control sequence" compile error. **Fix:** add `\DeclareRobustCommand{\yen}{\textyen}` (load `textcomp`/`amsfonts`) or define `\newcommand{\yen}{\textyen}`/`\usepackage{gensymb}`, or replace all `\yen` with `JPY`/¥.
- **Document class.** Generic `\documentclass[10pt,twocolumn]{article}` (L1). NeurIPS camera-ready requires `neurips_2026.sty`; MLSys uses its own style. Confirm the target style file and swap the preamble accordingly (margins, `\yen`, blind vs named author).

### P2 — Verify / hygiene
- **`table` vs `table*` in 2-column mode.** `related_work.tex` L20 correctly uses `\begin{table*}` for the 8-column positioning table. All body tables (Tables 1–6) use single-column `\begin{table}[t]` and appear width-appropriate (5–7 columns). Tab:twentytask (7 cols, L177–187) and Tab:joint (6 cols, L197–206) are the widest single-column tables — verify they fit `\columnwidth` once compiled with the target style; promote to `table*` only if overflow occurs.
- **Undefined macros:** static scan finds only `\yen`. `\textsc`, `\mathbb`/`\mathbb{N}`, `\operatorname`, `\checkmark`, `\partial`, `\tag`/`\label` usages all supported by loaded packages.
- **Caption/label hygiene:** every `\caption` is immediately followed by `\label` (L59–60, L157–158, L175–176, L195–196, L216–217, L235–236, L257–258, L282–283, related_work L23–24). All `\ref` targets exist: `sec:empirical/method/system/eval/related/concl`, `tab:depth_decay/pareto/twentytask/joint/head2/gen/econ/pending`, `eq:lagrangian/head1/head1_sel`, `alg:batch_union`. No dangling labels detected.
- **Algorithm:** `algorithmic` env (L109–127) matches loaded `algorithmic` package; label `alg:batch_union` (L111) referenced at L107, L108.
- **Bibliography:** `\bibliographystyle{plain}` (L320), `\bibliography{references}` (L321); `references.bib` present with 16 entries, all matching cite keys used (`moeinfinity2024`, `pregatedmoe2023`, `eliseev2023mixtral`, `adapmoe2024`, `promoe2024`, `hobbit2024`, `skliar2024cachecond`, `fate2025`, `wang2025specmoeoff`, `chen2025spmoe`, `wang2025specter`, `kim2026flashmoe`, `mcdanel2026moespec`, `wu2026routeradapt`, `lin2026edge0`, `lin2026pagedmoe`, `kim2026cecar`). No missing `\cite` targets detected.
- **Appendix:** `\appendix` (L317) then `\input{appendix}` (L318); `appendix.tex` ends with `\endinput` (L658) — valid.
- **Theorem env:** `\newtheorem{theorem}` (L4) used at appendix L329.

### P3 — Nice to have
- Add `\ref{app:theorem1}` / `\ref{app:theorem2}` cross-references where main text says "Theorem 1/2, Appendix" as plain text (L40, L107).
- Consider `siunitx` for units (`\tok/s`, `\ms/cycle`) — optional.

---

## 4. Priority P1/P2 Fill-In Checklist

Every `\textcolor{red}{[PENDING: P1/P2]}` cell below maps to the exact benchmark command that fills it. The launch template is the single-command reproduction block from `appendix.tex` L585–599 (PristineServerSession, `benchmarks/harness_common.py:369–441`), with the per-sweep profile from `EXPERIMENTS` registry (`benchmarks/harness_common.py:77–250`). The exact per-sweep subcommand is not specified in the `.tex` — insert it from the registry once each sweep is run.

**Benchmark fill-in command template (appendix L585–599):**
```bash
export OMLX_HOTROUTE_REPO=/Users/Shared/projects/moe-hotroute
export OMLX_HOTROUTE_PROFILES_JSON=$OMLX_HOTROUTE_REPO/artifacts/deepseek_v41_profiles_v2.json
export OMLX_V41_PREFETCH_DEPTH=2
export OMLX_V41_WARM_NOSYNC_40L=0
export OMLX_V41_ADAPTIVE_PREFETCH=64
export OMLX_V41_PREFETCH_MIN_SCORE=0.50
export OMLX_V41_PREFETCH_MIN_SCORE_L2=0.55
export OMLX_V41_PREFETCH_MAX=4
export OMLX_V41_PREFETCH_L2_MAX=3
export OMLX_V41_DIRECT_SLOT_MIN_SCORE=0.75
export OMLX_HOTROUTE_HEAD2_WEIGHTS=$OMLX_HOTROUTE_REPO/artifacts/hotroute_head2.safetensors
unset OMLX_STEER_PROFILES
export OMLX_HOTROUTE_PROFILE=<profile>      # <- set per sweep below
omlx serve --model-dir /Volumes/Models/omlx-models --host 127.0.0.1 --port 8080
# then: run the named report/harness sweep inside PristineServerSession and write the report JSON verbatim
```

| # | Pending cell (location) | Pri | Exact benchmark command / fill-in | Target report to populate |
|---|-------------------------|-----|-----------------------------------|---------------------------|
| 1 | Full HumanEval-164 / GSM8K / NIAH QualityBench — abstract L23; Table 5 placeholder L288 ("replaces 5-guard `max_tokens=420` diagnostic"); L297; Limitations L311 | **P1** | Template above + profile `E10=joint_fast_v2` or `E11=joint_turbo_v2`; run full (un-truncated) HumanEval-164/GSM8K/NIAH QualityBench sweep; write numbers verbatim | `joint_breakthrough_report.json` / new quality-bench report |
| 2 | 1-bit UD-IQ1_M live speed/quality (B1 baseline) — abstract L23; Table 5 pending L289 ("`KLD=0.1033`, Top-1 `91.03%` (roster only)"); L311 | **P1** | Template above; experiment `B1_1bit` (rostered, appendix L572: "E0–E9 plus B1_1bit"); live speed/quality run | `B1_1bit` report in `benchmarks/results/` |
| 3 | GLM-5.3-Flash live offload + MTP paired A/B — abstract L23; Table 6 row L270; L290 ("`173.62 GiB > 172 GiB` wired cap"); L311 | **P1** | Template above; model-dir → GLM-5.3-Flash checkpoint; **blocker:** 173.62 GiB resident exceeds 172 GiB wired cap — reduce resident working set or raise wired cap before running | GLM-5.3-Flash offload A/B report |
| 4 | M5 Pro 64 GB physical SSD-offload paired A/B — abstract L23; Table 5 row L246 is GLM (P1), M5 Pro sweep is L291 ("`NemoChonk-Nano-95B r=0.65–0.75`"); L311 | **P2** | Template above on M5 Pro 64 GB kit (appendix L520 "Companion kit & M5 Pro 64 GB"); model `NemoChonk-Nano-95B`, sweep `r=0.65–0.75` | M5 Pro paired A/B report |
| 5 | S0 vs R10 `2×2` orthogonality (LuckyRoute independent of R10 kernels) — L147 ("`S0+LuckyRoute orthogonality row is [PENDING: P1]`"); L292 ("`do not claim 5.5×–6.3× vs S0 yet`"); L297; L311 | **P1** | Template above; kernel-vs-algorithm waterfall on DeepSeek-V4.1 only: `S0 stock → S1 R10 lossless → S2 Head 2 → S3 Head 1 → S4 Head 0` (L147); measure the `S0+LuckyRoute` orthogonality row; do **not** claim `5.5×–6.3×` vs S0 until measured | `joint_breakthrough_report.json` orthogonality row |
| 6 | (Related) `GLM-5.3-Flash (288E)` row in Table 5 — L246 "`[PENDING: P1 --- F_NOCACHE streaming ready]`" | **P1** | Same as #3 (GLM-5.3-Flash live offload); note `F_NOCACHE` streaming ready | Table 5 GLM row |

**Already-run (do not refill):** E8 (`taper_fast_bu_rp`), E10 (`joint_fast_v2`), E11 (`joint_turbo_v2`) in Table 3; E13 (`lucky_pareto_v3`, P1) and E14 (`lucky_speed_v3`, P1) listed in appendix registry L619–624 but not in any table.

---

## Summary

- **Notation:** 4 mismatches to unify — layer index `L` vs `\ell`, top-k `K` vs `k`, expert count `E` vs `n_e`, anchor/slope `\gamma_0,\beta` vs `p_0,\beta` (plus `p_L(e)` vs `p_b` name collision). KL exponent `\hat{\gamma}=2.361` is consistent. Exact line numbers listed in §1.
- **Numerics:** 2 real conflicts (KL sweep point sets `{0.215,0.296,0.354}` vs `{0.20,0.40,0.70}` for the same `3.093 s^{2.361}` fit; Head-2 `28.5` vs `28.53 MB` / `NE` vs `E`), 1 undefined value (`E10 8.4 GB` vs Table 3 `104.4 GB`), 1 E8 profile/metric mapping ambiguity (`48.8` vs `53.38` across different metrics), plus minor rounding items. All headline figures (238×, 98.5×, 108.9×, p50=0.196, 0.18% gap, 7,680 slots, 74.60% F1, 20.73→53.38 tok/s, 13.8× SSD, FX ¥ conversions) cross-check. See §2.
- **Compilation:** P1 blocker — `\yen` undefined (will fail pdfLaTeX); confirm target conference style (`article` is generic). P2 — `table*` correctly used for the wide related-work table; verify single-column table widths; caption/label and bibliography hygiene OK. No TeX engine available locally — compile before submission. See §3.
- **P1/P2 fill-ins:** 6 pending cells mapped to the exact benchmark command template (§4), each tied to a profile/report; insert verified numbers verbatim and remove the `[PENDING: …]` markers before camera-ready.

**Next step:** fix `\yen` + notation unification, resolve the 2 numeric conflicts, then run the 6 pending sweeps and paste results into Table 5 / Table `pending` / abstract, replacing every `[PENDING: P1/P2]` cell.