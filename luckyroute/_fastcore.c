#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define LR_EXPORT __attribute__((visibility("default")))
#else
#define LR_EXPORT
#endif

typedef struct {
    int64_t start;
    int64_t end;
    int64_t len;
    int64_t eid;
    int32_t orig_idx;
    int32_t file_group;
    int32_t tname_id;
} lr_slice_t;

static int cmp_slice(const void *a, const void *b) {
    const lr_slice_t *x = (const lr_slice_t *)a;
    const lr_slice_t *y = (const lr_slice_t *)b;
    if (x->file_group != y->file_group) return (x->file_group > y->file_group) - (x->file_group < y->file_group);
    if (x->start != y->start) return (x->start > y->start) - (x->start < y->start);
    if (x->len != y->len) return (x->len > y->len) - (x->len < y->len);
    if (x->eid != y->eid) return (x->eid > y->eid) - (x->eid < y->eid);
    if (x->tname_id != y->tname_id) return (x->tname_id > y->tname_id) - (x->tname_id < y->tname_id);
    return (x->orig_idx > y->orig_idx) - (x->orig_idx < y->orig_idx);
}

typedef struct {
    int64_t s;
    int64_t e;
} lr_iv_t;

static int cmp_iv(const void *a, const void *b) {
    const lr_iv_t *x = (const lr_iv_t *)a;
    const lr_iv_t *y = (const lr_iv_t *)b;
    if (x->s != y->s) return (x->s > y->s) - (x->s < y->s);
    return (x->e > y->e) - (x->e < y->e);
}

static int64_t compute_useful_bytes_c(const lr_slice_t *items, int32_t count, int64_t run_start) {
    if (count <= 0) return 0;
    lr_iv_t *ivs = (lr_iv_t *)malloc((size_t)count * sizeof(lr_iv_t));
    if (!ivs) return 0;
    int32_t m = 0;
    for (int32_t i = 0; i < count; i++) {
        int64_t s = items[i].start - run_start;
        int64_t e = s + items[i].len;
        if (e > s) {
            ivs[m].s = s;
            ivs[m].e = e;
            m++;
        }
    }
    if (m == 0) {
        free(ivs);
        return 0;
    }
    qsort(ivs, (size_t)m, sizeof(lr_iv_t), cmp_iv);
    int64_t total = 0;
    int64_t cur_s = ivs[0].s;
    int64_t cur_e = ivs[0].e;
    for (int32_t i = 1; i < m; i++) {
        if (ivs[i].s <= cur_e) {
            if (ivs[i].e > cur_e) cur_e = ivs[i].e;
        } else {
            total += cur_e - cur_s;
            cur_s = ivs[i].s;
            cur_e = ivs[i].e;
        }
    }
    total += cur_e - cur_s;
    free(ivs);
    return total;
}

LR_EXPORT int32_t fast_merge_io_runs(
    int32_t n,
    const int32_t *file_groups,
    const int64_t *offsets,
    const int64_t *lengths,
    const int64_t *expert_ids,
    const int32_t *tname_ids,
    int64_t max_gap_bytes,
    int64_t max_run_bytes,
    int32_t *out_order,
    int32_t *out_run_fg,
    int64_t *out_run_start,
    int64_t *out_run_len,
    int32_t *out_run_count_items,
    int64_t *out_run_useful,
    int64_t *out_run_gap
) {
    if (n <= 0) return 0;
    lr_slice_t *arr = (lr_slice_t *)malloc((size_t)n * sizeof(lr_slice_t));
    if (!arr) return -1;
    for (int32_t i = 0; i < n; i++) {
        arr[i].start = offsets[i];
        arr[i].len = lengths[i];
        arr[i].end = offsets[i] + lengths[i];
        arr[i].eid = expert_ids[i];
        arr[i].orig_idx = i;
        arr[i].file_group = file_groups[i];
        arr[i].tname_id = tname_ids[i];
    }
    qsort(arr, (size_t)n, sizeof(lr_slice_t), cmp_slice);
    for (int32_t i = 0; i < n; i++) out_order[i] = arr[i].orig_idx;

    int32_t n_runs = 0;
    int32_t cur_fg = arr[0].file_group;
    int64_t cur_start = arr[0].start;
    int64_t cur_end = arr[0].end;
    int32_t run_beg = 0;

    for (int32_t i = 1; i <= n; i++) {
        int flush = (i == n);
        if (!flush) {
            int64_t gap = arr[i].start - cur_end;
            if (gap < 0) gap = 0;
            int64_t new_end = arr[i].end > cur_end ? arr[i].end : cur_end;
            int same_fg = (arr[i].file_group == cur_fg);
            int fits = (new_end - cur_start <= max_run_bytes) || (new_end <= cur_end);
            if (!(same_fg && gap <= max_gap_bytes && fits)) flush = 1;
        }
        if (flush) {
            int64_t rlen = cur_end - cur_start;
            if (rlen < 0) rlen = 0;
            int32_t cnt = i - run_beg;
            int64_t useful = compute_useful_bytes_c(arr + run_beg, cnt, cur_start);
            int64_t gap_b = rlen - useful;
            if (gap_b < 0) gap_b = 0;
            out_run_fg[n_runs] = cur_fg;
            out_run_start[n_runs] = cur_start;
            out_run_len[n_runs] = rlen;
            out_run_count_items[n_runs] = cnt;
            out_run_useful[n_runs] = useful;
            out_run_gap[n_runs] = gap_b;
            n_runs++;
            if (i < n) {
                cur_fg = arr[i].file_group;
                cur_start = arr[i].start;
                cur_end = arr[i].end;
                run_beg = i;
            }
        } else {
            if (arr[i].end > cur_end) cur_end = arr[i].end;
        }
    }
    free(arr);
    return n_runs;
}

LR_EXPORT int32_t fast_elastic_reclaim(
    int32_t n_layers,
    int32_t n_slots,
    int32_t reclaim,
    const int64_t *base_caps,
    const int64_t *min_caps,
    const double *layer_sens,
    double kl_scale,
    double kl_convex_power,
    int64_t *caps
) {
    if (n_layers <= 0 || n_slots <= 0) return 0;
    double *marg = (double *)malloc((size_t)n_layers * sizeof(double));
    double *inv_base = (double *)malloc((size_t)n_layers * sizeof(double));
    double *cur_k = (double *)malloc((size_t)n_layers * sizeof(double));
    if (!marg || !inv_base || !cur_k) {
        free(marg); free(inv_base); free(cur_k);
        return 0;
    }
    for (int32_t l = 0; l < n_layers; l++) {
        int64_t base_c = base_caps[l] > 0 ? base_caps[l] : 1;
        inv_base[l] = 1.0 / (double)base_c;
        int64_t c = caps[l];
        double d = (c >= base_c) ? 0.0 : (double)(base_c - c) * inv_base[l];
        cur_k[l] = (d <= 0.0) ? 0.0 : kl_scale * layer_sens[l] * pow(d, kl_convex_power);
        if (reclaim) {
            if (c <= min_caps[l]) { marg[l] = INFINITY; }
            else {
                double d0 = (double)(base_c - (c - 1)) * inv_base[l];
                double k0 = (c - 1 >= base_c) ? 0.0 : kl_scale * layer_sens[l] * pow(d0, kl_convex_power);
                marg[l] = k0 - cur_k[l];
            }
        } else {
            if (c >= base_caps[l]) { marg[l] = -INFINITY; }
            else {
                double d1 = (double)(base_c - (c + 1)) * inv_base[l];
                double k1 = (c + 1 >= base_c) ? 0.0 : kl_scale * layer_sens[l] * pow(d1, kl_convex_power);
                marg[l] = cur_k[l] - k1;
            }
        }
    }
    int32_t moved = 0;
    for (int32_t s = 0; s < n_slots; s++) {
        int32_t best_l = -1;
        double best_v = reclaim ? INFINITY : -INFINITY;
        for (int32_t l = 0; l < n_layers; l++) {
            double v = marg[l];
            if (reclaim) {
                if (v < best_v - 1e-15 || (fabs(v - best_v) <= 1e-15 && l > best_l)) { best_v = v; best_l = l; }
            } else {
                if (v > best_v + 1e-15 || (fabs(v - best_v) <= 1e-15 && (best_l < 0 || l < best_l))) { best_v = v; best_l = l; }
            }
        }
        if (best_l < 0) break;
        int64_t base_c = base_caps[best_l] > 0 ? base_caps[best_l] : 1;
        int64_t c = caps[best_l] + (reclaim ? -1 : 1);
        caps[best_l] = c;
        moved++;
        double d = (c >= base_c) ? 0.0 : (double)(base_c - c) * inv_base[best_l];
        cur_k[best_l] = (d <= 0.0) ? 0.0 : kl_scale * layer_sens[best_l] * pow(d, kl_convex_power);
        if (reclaim) {
            if (c <= min_caps[best_l]) { marg[best_l] = INFINITY; }
            else {
                double d0 = (double)(base_c - (c - 1)) * inv_base[best_l];
                double k0 = (c - 1 >= base_c) ? 0.0 : kl_scale * layer_sens[best_l] * pow(d0, kl_convex_power);
                marg[best_l] = k0 - cur_k[best_l];
            }
        } else {
            if (c >= base_caps[best_l]) { marg[best_l] = -INFINITY; }
            else {
                double d1 = (double)(base_c - (c + 1)) * inv_base[best_l];
                double k1 = (c + 1 >= base_c) ? 0.0 : kl_scale * layer_sens[best_l] * pow(d1, kl_convex_power);
                marg[best_l] = cur_k[best_l] - k1;
            }
        }
    }
    free(marg); free(inv_base); free(cur_k);
    return moved;
}

typedef struct {
    int32_t n_nodes;
    int32_t max_sz;
    int32_t use_h2;
    double gpu_base_s;
    double gpu_per_tok_s;
    double io_coeff_s;
    double tie_rel_tol;
    const uint64_t *child_mask;
    const double *node_acc;
    const int32_t *cold_offsets;
    const int32_t *cold_items;
    int32_t n_cold_pool;
    double best_tps;
    double best_cold;
    int32_t best_sz;
    uint64_t best_mask;
} lr_tree_ctx_t;

static double eval_tree_mask(lr_tree_ctx_t *ctx, uint64_t mask, int32_t cnt, double *out_cold) {
    double acc = 0.0;
    uint64_t tmp = mask;
    while (tmp) {
        int i = __builtin_ctzll(tmp);
        acc += ctx->node_acc[i];
        tmp &= tmp - 1;
    }
    double cold;
    if (ctx->use_h2) {
        int32_t c_cnt = 0;
        uint8_t *seen = (ctx->n_cold_pool > 0) ? (uint8_t *)calloc((size_t)ctx->n_cold_pool, 1) : NULL;
        tmp = mask;
        while (tmp) {
            int i = __builtin_ctzll(tmp);
            int32_t start = ctx->cold_offsets[i];
            int32_t end = ctx->cold_offsets[i + 1];
            for (int32_t p = start; p < end; p++) {
                int32_t cid = ctx->cold_items[p];
                if (seen && cid >= 0 && cid < ctx->n_cold_pool && !seen[cid]) {
                    seen[cid] = 1;
                    c_cnt++;
                }
            }
            tmp &= tmp - 1;
        }
        free(seen);
        cold = (double)c_cnt;
    } else {
        cold = ctx->node_acc[ctx->n_nodes + (cnt > 0 ? cnt - 1 : 0)];
    }
    int32_t n_draft = cnt > 0 ? cnt - 1 : 0;
    double gpu_t = ctx->gpu_base_s + ctx->gpu_per_tok_s * (double)n_draft;
    double io_t = cold * ctx->io_coeff_s;
    double cyc_t = gpu_t > io_t ? gpu_t : io_t;
    if (cyc_t < 1e-12) cyc_t = 1e-12;
    *out_cold = cold;
    return acc / cyc_t;
}

static int tree_better(double tps, double cold, int32_t sz, double btps, double bcold, int32_t bsz, double tol) {
    if (btps < 0.0) return 1;
    double denom = btps > 1e-12 ? btps : 1e-12;
    double rel = (tps - btps) / denom;
    if (rel > tol) return 1;
    if (fabs(rel) <= tol) {
        if (cold < bcold - 1e-12) return 1;
        if (fabs(cold - bcold) <= 1e-12 && sz < bsz) return 1;
    }
    return 0;
}

static void dfs_subtree(lr_tree_ctx_t *ctx, uint64_t cur_mask, int32_t cur_cnt, uint64_t frontier) {
    if (cur_cnt >= 2 || ctx->n_nodes == 1 || ctx->max_sz == 1) {
        double cold = 0.0;
        double tps = eval_tree_mask(ctx, cur_mask, cur_cnt, &cold);
        if (tree_better(tps, cold, cur_cnt, ctx->best_tps, ctx->best_cold, ctx->best_sz, ctx->tie_rel_tol)) {
            ctx->best_tps = tps;
            ctx->best_cold = cold;
            ctx->best_sz = cur_cnt;
            ctx->best_mask = cur_mask;
        }
    }
    if (cur_cnt >= ctx->max_sz || frontier == 0ULL) return;
    uint64_t rem = frontier;
    while (rem) {
        int i = __builtin_ctzll(rem);
        uint64_t bit = 1ULL << i;
        rem &= rem - 1;
        uint64_t next_frontier = (frontier & ~bit & ~(bit - 1)) | ctx->child_mask[i];
        dfs_subtree(ctx, cur_mask | bit, cur_cnt + 1, next_frontier);
    }
}

LR_EXPORT int32_t fast_draft_tree_prune(
    int32_t n_nodes,
    int32_t max_sz,
    int32_t use_h2,
    double gpu_base_s,
    double gpu_per_tok_s,
    double io_coeff_s,
    double tie_rel_tol,
    const uint64_t *child_mask,
    const double *node_acc,
    const int32_t *cold_offsets,
    const int32_t *cold_items,
    int32_t n_cold_pool,
    uint64_t *out_mask
) {
    if (n_nodes <= 0 || n_nodes > 64 || max_sz < 1) return -1;
    lr_tree_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_nodes = n_nodes;
    ctx.max_sz = max_sz;
    ctx.use_h2 = use_h2;
    ctx.gpu_base_s = gpu_base_s;
    ctx.gpu_per_tok_s = gpu_per_tok_s;
    ctx.io_coeff_s = io_coeff_s;
    ctx.tie_rel_tol = tie_rel_tol;
    ctx.child_mask = child_mask;
    ctx.node_acc = node_acc;
    ctx.cold_offsets = cold_offsets;
    ctx.cold_items = cold_items;
    ctx.n_cold_pool = n_cold_pool;
    ctx.best_tps = -1.0;
    ctx.best_cold = INFINITY;
    ctx.best_sz = 1;
    ctx.best_mask = 1ULL;
    dfs_subtree(&ctx, 1ULL, 1, child_mask[0]);
    *out_mask = ctx.best_mask;
    return __builtin_popcountll(ctx.best_mask);
}

LR_EXPORT int32_t fast_joint_alloc_dp(
    int32_t n_layers,
    int32_t target,
    const int32_t *n_choices,
    const int32_t *offsets,
    const double *costs,
    int32_t *out_choice_idx
) {
    if (n_layers <= 0 || target < 0) return -1;
    double *dp = (double *)malloc((size_t)(target + 1) * sizeof(double));
    double *next_dp = (double *)malloc((size_t)(target + 1) * sizeof(double));
    int32_t *parent = (int32_t *)malloc((size_t)n_layers * (size_t)(target + 1) * sizeof(int32_t));
    if (!dp || !next_dp || !parent) {
        free(dp); free(next_dp); free(parent);
        return -1;
    }
    for (int32_t t = 0; t <= target; t++) dp[t] = INFINITY;
    dp[0] = 0.0;
    for (int32_t l = 0; l < n_layers; l++) {
        int32_t m = n_choices[l];
        int32_t base = l * (target + 1);
        for (int32_t t = 0; t <= target; t++) {
            next_dp[t] = INFINITY;
            parent[base + t] = -1;
        }
        for (int32_t c = 0; c < m; c++) {
            int32_t off = offsets[l * 512 + c];
            double cost = costs[l * 512 + c];
            if (off > target) continue;
            for (int32_t t = 0; t <= target - off; t++) {
                double prev = dp[t];
                if (!isfinite(prev)) continue;
                double v = prev + cost;
                if (v < next_dp[t + off]) {
                    next_dp[t + off] = v;
                    parent[base + t + off] = c;
                }
            }
        }
        memcpy(dp, next_dp, (size_t)(target + 1) * sizeof(double));
    }
    int32_t ok = isfinite(dp[target]) ? 0 : -2;
    if (ok == 0) {
        int32_t cur = target;
        for (int32_t l = n_layers - 1; l >= 0; l--) {
            int32_t c = parent[l * (target + 1) + cur];
            out_choice_idx[l] = c;
            cur -= offsets[l * 512 + c];
        }
    }
    free(dp); free(next_dp); free(parent);
    return ok;
}

LR_EXPORT int32_t fast_batch_affinity_select(
    int32_t n_experts,
    int32_t budget,
    int32_t n_seeds,
    const double *scores,
    const double *affinity,
    int32_t *out_selected
) {
    if (n_experts <= 0 || budget <= 0) return 0;
    int32_t k = budget < n_experts ? budget : n_experts;
    uint8_t *used = (uint8_t *)calloc((size_t)n_experts, 1);
    if (!used) return -1;
    double best_obj = -INFINITY;
    int seeds = n_seeds < n_experts ? n_seeds : n_experts;
    if (seeds < 1) seeds = 1;
    int32_t best_cnt = 0;
    for (int32_t s = 0; s < seeds; s++) {
        memset(used, 0, (size_t)n_experts);
        int32_t cur_set[256];
        int32_t cnt = 0;
        double obj = 0.0;
        int32_t first = s;
        used[first] = 1;
        cur_set[cnt++] = first;
        obj += scores[first];
        while (cnt < k && cnt < 256) {
            int32_t bi = -1;
            double bv = -INFINITY;
            for (int32_t i = 0; i < n_experts; i++) {
                if (used[i]) continue;
                double v = scores[i];
                for (int32_t j = 0; j < cnt; j++) v += affinity[i * n_experts + cur_set[j]];
                if (v > bv) { bv = v; bi = i; }
            }
            if (bi < 0) break;
            used[bi] = 1;
            cur_set[cnt++] = bi;
            obj += bv;
        }
        if (obj > best_obj) {
            best_obj = obj;
            memcpy(out_selected, cur_set, (size_t)cnt * sizeof(int32_t));
            best_cnt = cnt;
        }
    }
    free(used);
    return best_cnt;
}

LR_EXPORT void fast_route_batch_union_f32(
    int32_t batch_size,
    int32_t n_experts,
    int32_t topk,
    const float *logits,
    const float *bias,
    int32_t *out_indices,
    float *out_scores
) {
    if (batch_size <= 0 || n_experts <= 0 || topk <= 0) return;
    int32_t k = topk < n_experts ? topk : n_experts;
    for (int32_t b = 0; b < batch_size; b++) {
        const float *row = logits + (size_t)b * (size_t)n_experts;
        int32_t *idx_out = out_indices + (size_t)b * (size_t)k;
        float *sc_out = out_scores + (size_t)b * (size_t)k;
        for (int32_t j = 0; j < k; j++) { idx_out[j] = -1; sc_out[j] = -INFINITY; }
        for (int32_t e = 0; e < n_experts; e++) {
            float v = row[e] + (bias ? bias[e] : 0.0f);
            int32_t pos = k;
            while (pos > 0 && v > sc_out[pos - 1]) pos--;
            if (pos < k) {
                for (int32_t j = k - 1; j > pos; j--) {
                    sc_out[j] = sc_out[j - 1];
                    idx_out[j] = idx_out[j - 1];
                }
                sc_out[pos] = v;
                idx_out[pos] = e;
            }
        }
    }
}

LR_EXPORT void fast_online_clique_step(
    int32_t n_experts,
    int32_t top_b,
    double decay,
    const int32_t *active_ids,
    int32_t n_active,
    double *lrfu_scores,
    double *clique_mat
) {
    if (n_experts <= 0) return;
    for (int32_t i = 0; i < n_experts; i++) lrfu_scores[i] *= decay;
    for (int32_t a = 0; a < n_active; a++) {
        int32_t u = active_ids[a];
        if (u < 0 || u >= n_experts) continue;
        lrfu_scores[u] += 1.0;
        for (int32_t b = a + 1; b < n_active && b < a + top_b; b++) {
            int32_t v = active_ids[b];
            if (v < 0 || v >= n_experts) continue;
            clique_mat[(size_t)u * (size_t)n_experts + (size_t)v] += 1.0;
            clique_mat[(size_t)v * (size_t)n_experts + (size_t)u] += 1.0;
        }
    }
}

LR_EXPORT void fast_clique_edge_update(
    int32_t n_experts,
    int32_t top_b,
    float decay,
    int32_t step,
    const int32_t *src_ids,
    int32_t n_src,
    const int32_t *dst_ids,
    int32_t n_dst,
    int16_t *ids,
    float *weights,
    float *row_w,
    int32_t *row_ts
) {
    if (n_experts <= 0 || top_b <= 0 || n_src <= 0 || n_dst <= 0) return;
    for (int32_t si = 0; si < n_src; si++) {
        int32_t s = src_ids[si];
        if (s < 0 || s >= n_experts) continue;
        size_t base = (size_t)s * (size_t)top_b;
        row_w[s] = row_w[s] * decay + 1.0f;
        row_ts[s] = step;
        for (int32_t j = 0; j < top_b; j++) weights[base + j] *= decay;
        for (int32_t di = 0; di < n_dst; di++) {
            int32_t d = dst_ids[di];
            if (d < 0 || d >= n_experts) continue;
            int32_t hit = -1, empty = -1, min_j = 0;
            float min_w = weights[base];
            for (int32_t j = 0; j < top_b; j++) {
                int16_t cur = ids[base + j];
                if (cur == (int16_t)d) { hit = j; break; }
                if (cur < 0 && empty < 0) empty = j;
                if (weights[base + j] < min_w) { min_w = weights[base + j]; min_j = j; }
            }
            if (hit >= 0) {
                weights[base + hit] += 1.0f;
            } else if (empty >= 0) {
                ids[base + empty] = (int16_t)d;
                weights[base + empty] = 1.0f;
            } else if (min_w <= 1.0f) {
                ids[base + min_j] = (int16_t)d;
                weights[base + min_j] = 1.0f;
            } else {
                weights[base + min_j] -= 0.5f;
            }
        }
    }
}

LR_EXPORT void fast_clique_noisy_or(
    int32_t n_experts,
    int32_t top_b,
    float kappa,
    const int32_t *src_ids,
    int32_t n_src,
    const int16_t *ids,
    const float *weights,
    const float *row_w,
    float *out_probs
) {
    if (n_experts <= 0) return;
    memset(out_probs, 0, (size_t)n_experts * sizeof(float));
    if (top_b <= 0 || n_src <= 0) return;
    double *log_not = (double *)calloc((size_t)n_experts, sizeof(double));
    if (!log_not) return;
    for (int32_t si = 0; si < n_src; si++) {
        int32_t s = src_ids[si];
        if (s < 0 || s >= n_experts) continue;
        float rw = row_w[s];
        if (rw <= 1e-9f) continue;
        double denom = (double)rw + (double)kappa;
        size_t base = (size_t)s * (size_t)top_b;
        for (int32_t j = 0; j < top_b; j++) {
            int32_t d = (int32_t)ids[base + j];
            if (d < 0 || d >= n_experts) continue;
            double p_u = (double)weights[base + j] / denom;
            if (p_u > 1e-6) {
                if (p_u > 0.999) p_u = 0.999;
                log_not[d] += log(1.0 - p_u);
            }
        }
    }
    for (int32_t d = 0; d < n_experts; d++) {
        if (log_not[d] < 0.0) out_probs[d] = (float)(1.0 - exp(log_not[d]));
    }
    free(log_not);
}

LR_EXPORT void fast_sprt_observe_kls(
    int64_t n,
    const double *kls,
    double coeff,
    double mid,
    double *io_n_tokens,
    double *io_sum_kl,
    double *io_sum_kl_sq,
    double *io_llr
) {
    if (n <= 0) return;
    double sum_kl = 0.0, sum_sq = 0.0, sum_dev = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double v = kls[i];
        if (v < 0.0) v = 0.0;
        sum_kl += v;
        sum_sq += v * v;
        sum_dev += v - mid;
    }
    *io_n_tokens += (double)n;
    *io_sum_kl += sum_kl;
    *io_sum_kl_sq += sum_sq;
    *io_llr += coeff * sum_dev;
}

LR_EXPORT void fast_elastic_sim_profile(
    int32_t n_layers,
    int32_t n_steps,
    int32_t batch_size,
    int32_t reclaim_band,
    int32_t restore_band,
    double slot_gib,
    double kv_gib_per_tok,
    double usable_gib,
    double kl_scale,
    double kl_convex_power,
    const int32_t *grid_ctx,
    const int64_t *base_caps,
    const int64_t *min_caps,
    const double *layer_sens,
    int64_t *out_final_caps,
    int32_t *out_rebalance_count,
    int32_t *out_all_conserved
) {
    if (n_layers <= 0 || n_steps <= 0) return;
    int64_t *caps = (int64_t *)malloc((size_t)n_layers * sizeof(int64_t));
    if (!caps) return;
    memcpy(caps, base_caps, (size_t)n_layers * sizeof(int64_t));
    int64_t base_sum = 0, min_sum = 0;
    for (int32_t l = 0; l < n_layers; l++) { base_sum += base_caps[l]; min_sum += min_caps[l]; }
    double min_exp_gib = (double)min_sum * slot_gib;
    int64_t high_water = 0;
    int32_t rebal = 0, conserved = 1;
    for (int32_t s = 0; s < n_steps; s++) {
        int32_t ctx = grid_ctx[s] > 0 ? grid_ctx[s] : 0;
        int64_t total_kv = (int64_t)ctx * (int64_t)batch_size;
        double kv_gib = (double)total_kv * kv_gib_per_tok;
        int64_t cur_sum = 0;
        for (int32_t l = 0; l < n_layers; l++) cur_sum += caps[l];
        double cur_exp_gib = (double)cur_sum * slot_gib;
        if (kv_gib + cur_exp_gib > usable_gib + 1e-12) {
            double band_kv = (double)(total_kv + reclaim_band) * kv_gib_per_tok;
            double max_kv = usable_gib - min_exp_gib;
            double target_kv = band_kv < max_kv ? band_kv : max_kv;
            if (target_kv < kv_gib) target_kv = kv_gib;
            double need_gib = (target_kv + cur_exp_gib) - usable_gib;
            int32_t slots_needed = need_gib > 0.0 ? (int32_t)ceil(need_gib / slot_gib) : 0;
            if (slots_needed > 0 && fast_elastic_reclaim(n_layers, slots_needed, 1, base_caps, min_caps, layer_sens, kl_scale, kl_convex_power, caps) > 0) {
                rebal++;
                if (total_kv > high_water) high_water = total_kv;
            }
        } else {
            if (total_kv > high_water) high_water = total_kv;
            int64_t rem_slots = base_sum - cur_sum;
            if (rem_slots > 0 && (total_kv == 0 || (high_water - total_kv) >= restore_band)) {
                double cushioned_kv = total_kv == 0 ? 0.0 : (double)(total_kv + reclaim_band) * kv_gib_per_tok;
                double surplus = usable_gib - (cushioned_kv + cur_exp_gib);
                int32_t n_rest = (int32_t)floor((surplus + 1e-12) / slot_gib);
                if (n_rest > 0 && fast_elastic_reclaim(n_layers, n_rest, 0, base_caps, min_caps, layer_sens, kl_scale, kl_convex_power, caps) > 0) {
                    rebal++;
                    high_water = total_kv;
                }
            }
        }
        int64_t final_sum = 0;
        for (int32_t l = 0; l < n_layers; l++) final_sum += caps[l];
        if (kv_gib + (double)final_sum * slot_gib > usable_gib + 1e-9) conserved = 0;
    }
    memcpy(out_final_caps, caps, (size_t)n_layers * sizeof(int64_t));
    *out_rebalance_count = rebal;
    *out_all_conserved = conserved;
    free(caps);
}

LR_EXPORT void fast_safeopt_predict_select(
    int32_t m_cands,
    int32_t d_feat,
    const double *phi,
    const double *w_kl,
    const double *a_kl_inv,
    const double *w_tps,
    const double *a_tps_inv,
    double beta,
    double tau_kl,
    double exploration_bonus,
    const uint8_t *blocked_mask,
    const uint8_t *exact_mask,
    double *out_mu_kl,
    double *out_sig_kl,
    double *out_ucb_kl,
    double *out_mu_tps,
    double *out_sig_tps,
    double *out_ucb_tps,
    int32_t *out_best_idx
) {
    int32_t d_t = d_feat + 1;
    int32_t best_idx = -1;
    double best_score = -1e300;
    double best_ucb_kl = 1e300;
    double inv_tau = tau_kl > 0.0 ? (1.0 / tau_kl) : 0.0;

    for (int32_t i = 0; i < m_cands; i++) {
        const double *pi = phi + (size_t)i * (size_t)d_feat;
        double mu_kl = 0.0, q_kl = 0.0;
        for (int32_t j = 0; j < d_feat; j++) {
            double pj = pi[j];
            mu_kl += pj * w_kl[j];
            const double *row = a_kl_inv + (size_t)j * (size_t)d_feat;
            double acc = 0.0;
            for (int32_t k = 0; k < d_feat; k++) acc += row[k] * pi[k];
            q_kl += pj * acc;
        }
        if (mu_kl < 0.0) mu_kl = 0.0;
        if (q_kl < 0.0) q_kl = 0.0;
        double sig_kl = sqrt(q_kl);

        double mu_tps = w_tps[0], q_tps = a_tps_inv[0];
        for (int32_t j = 0; j < d_feat; j++) {
            double pj = pi[j];
            mu_tps += pj * w_tps[j + 1];
            q_tps += 2.0 * pj * a_tps_inv[(j + 1) * d_t];
        }
        for (int32_t j = 0; j < d_feat; j++) {
            double pj = pi[j];
            const double *row = a_tps_inv + (size_t)(j + 1) * (size_t)d_t + 1;
            double acc = 0.0;
            for (int32_t k = 0; k < d_feat; k++) acc += row[k] * pi[k];
            q_tps += pj * acc;
        }
        if (q_tps < 0.0) q_tps = 0.0;
        double sig_tps = sqrt(q_tps);

        if (exact_mask && exact_mask[i]) { mu_kl = 0.0; sig_kl = 0.0; }
        double ucb_kl = mu_kl + beta * sig_kl;
        double ucb_tps = mu_tps + beta * sig_tps;

        if (out_mu_kl) out_mu_kl[i] = mu_kl;
        if (out_sig_kl) out_sig_kl[i] = sig_kl;
        if (out_ucb_kl) out_ucb_kl[i] = ucb_kl;
        if (out_mu_tps) out_mu_tps[i] = mu_tps;
        if (out_sig_tps) out_sig_tps[i] = sig_tps;
        if (out_ucb_tps) out_ucb_tps[i] = ucb_tps;

        int is_blocked = blocked_mask ? (blocked_mask[i] != 0) : 0;
        if (!is_blocked && (ucb_kl <= tau_kl + 1e-12)) {
            double score = ucb_tps + exploration_bonus * (sig_kl * inv_tau);
            if (best_idx < 0 || score > best_score || (score == best_score && ucb_kl < best_ucb_kl)) {
                best_idx = i; best_score = score; best_ucb_kl = ucb_kl;
            }
        }
    }
    if (out_best_idx) *out_best_idx = best_idx;
}

static void _pick_evict_victims(
    int32_t n_experts,
    int32_t layer_idx,
    int32_t t_step,
    int32_t k_ev,
    const uint8_t *res_l,
    const int32_t *lu_l,
    const float *crf_l,
    const int32_t *pin_l,
    float miss_short,
    float miss_long,
    float switch_miss_ratio,
    float lrfu_gamma,
    float switch_gamma,
    float clique_evict_weight,
    float switch_boost_mult,
    float kappa,
    int32_t n_h1,
    int32_t top_b,
    const int16_t *h1_ids,
    const float *h1_w,
    const float *h1_row_w,
    const float *act_fast,
    int32_t *out_victims,
    int32_t *out_count
) {
    *out_count = 0;
    if (k_ev <= 0 || n_experts <= 0) return;
    int32_t n_res = 0;
    for (int32_t e = 0; e < n_experts; ++e) if (res_l[e]) n_res++;
    if (n_res <= 0) return;
    if (k_ev > n_res) k_ev = n_res;

    int32_t *res_idx = (int32_t *)malloc((size_t)n_res * sizeof(int32_t));
    float *scores = (float *)malloc((size_t)n_res * sizeof(float));
    float *bases = (float *)malloc((size_t)n_res * sizeof(float));
    float *bases_sorted = (float *)malloc((size_t)n_res * sizeof(float));
    if (!res_idx || !scores || !bases || !bases_sorted) {
        free(res_idx); free(scores); free(bases); free(bases_sorted);
        return;
    }

    int32_t p = 0;
    int32_t in_sw = (miss_short > switch_miss_ratio * (miss_long > 0.02 ? miss_long : 0.02)) ? 1 : 0;
    float g_eff = in_sw ? switch_gamma : lrfu_gamma;
    for (int32_t e = 0; e < n_experts; ++e) {
        if (!res_l[e]) continue;
        res_idx[p] = e;
        int32_t dt = t_step - lu_l[e];
        if (dt < 0) dt = 0;
        float c_v = crf_l[e] > 0.0f ? crf_l[e] : 0.0f;
        float b = log1pf(c_v) * powf(g_eff, (float)dt);
        bases[p] = b; bases_sorted[p] = b; p++;
    }
    for (int32_t a = 1; a < n_res; ++a) {
        float key = bases_sorted[a];
        int32_t b_i = a - 1;
        while (b_i >= 0 && bases_sorted[b_i] > key) { bases_sorted[b_i + 1] = bases_sorted[b_i]; b_i--; }
        bases_sorted[b_i + 1] = key;
    }
    float med = bases_sorted[n_res / 2];
    if (n_res % 2 == 0) med = 0.5f * (bases_sorted[n_res / 2 - 1] + bases_sorted[n_res / 2]);
    float b_scale = med + 0.5f;
    float lam_c = clique_evict_weight * (in_sw ? switch_boost_mult : 1.0f);
    float *c_sup = (float *)calloc((size_t)n_experts, sizeof(float));
    if (c_sup && layer_idx > 0 && lam_c > 0.0f && n_h1 > 0) {
        int32_t src_l = layer_idx - 1;
        const float *prev_af = act_fast + (int64_t)src_l * n_experts;
        float w_sum = 0.0f;
        for (int32_t e = 0; e < n_experts; ++e) if (prev_af[e] > 0.05f) w_sum += prev_af[e];
        if (w_sum > 1e-8f) {
            float inv_w = 1.0f / w_sum;
            for (int32_t e = 0; e < n_experts; ++e) {
                float ae = prev_af[e];
                if (ae <= 0.05f) continue;
                float rw = h1_row_w[(int64_t)src_l * n_experts + e];
                if (rw <= 1e-9f) continue;
                float sc = (ae * inv_w) / (rw + kappa);
                const int16_t *r_ids = h1_ids + ((int64_t)src_l * n_experts + e) * top_b;
                const float *r_ws = h1_w + ((int64_t)src_l * n_experts + e) * top_b;
                for (int32_t s = 0; s < top_b; ++s) {
                    int16_t d = r_ids[s];
                    if (d >= 0 && d < n_experts) c_sup[d] += r_ws[s] * sc;
                }
            }
        }
    }
    for (int32_t i = 0; i < n_res; ++i) {
        int32_t e = res_idx[i];
        float pin_b = (pin_l[e] == t_step) ? 1e5f : 0.0f;
        float rec_t = 1e-6f * (float)lu_l[e];
        scores[i] = bases[i] + (lam_c * b_scale) * (c_sup ? c_sup[e] : 0.0f) + pin_b + rec_t;
    }
    free(c_sup);
    uint8_t *picked = (uint8_t *)calloc((size_t)n_res, 1);
    if (picked) {
        for (int32_t k = 0; k < k_ev; ++k) {
            int32_t best = -1; float best_s = 1e30f;
            for (int32_t i = 0; i < n_res; ++i) if (!picked[i] && scores[i] < best_s) { best_s = scores[i]; best = i; }
            if (best >= 0) { picked[best] = 1; out_victims[(*out_count)++] = res_idx[best]; }
        }
        free(picked);
    }
    free(res_idx); free(scores); free(bases); free(bases_sorted);
}

static int32_t _pick_evict_victim(
    int32_t n_experts,
    int32_t layer_idx,
    int32_t t_step,
    const uint8_t *res_l,
    const int32_t *lu_l,
    const float *crf_l,
    const int32_t *pin_l,
    float miss_short,
    float miss_long,
    float switch_miss_ratio,
    float lrfu_gamma,
    float switch_gamma,
    float clique_evict_weight,
    float switch_boost_mult,
    float kappa,
    int32_t n_h1,
    int32_t top_b,
    const int16_t *h1_ids,
    const float *h1_w,
    const float *h1_row_w,
    const float *act_fast
) {
    int32_t vic = -1;
    int32_t n_out = 0;
    _pick_evict_victims(
        n_experts, layer_idx, t_step, 1,
        res_l, lu_l, crf_l, pin_l,
        miss_short, miss_long, switch_miss_ratio,
        lrfu_gamma, switch_gamma, clique_evict_weight, switch_boost_mult, kappa,
        n_h1, top_b, h1_ids, h1_w, h1_row_w, act_fast,
        &vic, &n_out
    );
    return (n_out > 0) ? vic : -1;
}

LR_EXPORT void fast_online_clique_step_all_layers(
    int32_t n_layers,
    int32_t n_experts,
    int32_t top_b,
    int32_t track_h2,
    int32_t t_step,
    int32_t pf_window_horizon,
    float edge_decay,
    float kappa,
    float lrfu_gamma,
    float switch_gamma,
    float clique_fast_gamma,
    float clique_evict_weight,
    float switch_boost_mult,
    float switch_miss_ratio,
    float prefetch_threshold,
    float horizon2_weight,
    int32_t prefetch_k,
    int32_t has_zeroshot,
    const int32_t *layer_experts,
    const int32_t *layer_counts,
    int32_t max_experts_per_layer,
    const float *zeroshot_scores,
    const int64_t *capacities,
    int16_t *h1_ids,
    float *h1_w,
    float *h1_row_w,
    int32_t *h1_row_ts,
    int16_t *h2_ids,
    float *h2_w,
    float *h2_row_w,
    int32_t *h2_row_ts,
    uint8_t *resident,
    int64_t *res_count,
    int32_t *last_used,
    float *crf,
    float *act_fast,
    int32_t *pf_pin_step,
    int32_t *pf_pending_step,
    double *miss_ema_short,
    double *miss_ema_long,
    int64_t *stats_io,
    int32_t *out_prefetched_ids,
    int32_t *out_prefetched_counts
) {
    if (n_layers <= 0 || n_experts <= 0) return;
    int32_t n_h1 = n_layers > 1 ? n_layers - 1 : 0;
    int32_t n_h2 = (track_h2 && n_layers >= 3) ? n_layers - 2 : 0;
    int32_t stride_le = n_layers * n_experts;

    for (int32_t i = 0; i < stride_le; ++i) {
        act_fast[i] *= clique_fast_gamma;
    }

    for (int32_t l = 0; l < n_layers; ++l) {
        int32_t cnt = layer_counts[l];
        const int32_t *raw_ex = layer_experts + (int64_t)l * max_experts_per_layer;
        int32_t uniq_ex[256];
        int32_t stack_buf = 1;
        int32_t *u_ex = uniq_ex;
        int32_t *heap_ex = NULL;
        if (cnt > 256) {
            heap_ex = (int32_t *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int32_t));
            if (heap_ex) { u_ex = heap_ex; stack_buf = 0; }
        }
        int32_t u_cnt = 0;
        for (int32_t i = 0; i < cnt; ++i) {
            int32_t e = raw_ex[i];
            if (e < 0 || e >= n_experts) continue;
            int32_t dup = 0;
            for (int32_t j = 0; j < u_cnt; ++j) if (u_ex[j] == e) { dup = 1; break; }
            if (!dup) u_ex[u_cnt++] = e;
        }
        stats_io[0] += u_cnt;

        uint8_t *res_l = resident + (int64_t)l * n_experts;
        int32_t *lu_l = last_used + (int64_t)l * n_experts;
        float *crf_l = crf + (int64_t)l * n_experts;
        float *af_l = act_fast + (int64_t)l * n_experts;
        int32_t *pin_l = pf_pin_step + (int64_t)l * n_experts;
        int32_t *pend_l = pf_pending_step + (int64_t)l * n_experts;

        int32_t l_misses = 0;
        uint8_t res_snapshot[256];
        uint8_t *res_snap = res_snapshot;
        uint8_t *heap_snap = NULL;
        if (u_cnt > 256) {
            heap_snap = (uint8_t *)malloc((size_t)u_cnt);
            if (!heap_snap) {
                if (!stack_buf) free(heap_ex);
                return;
            }
            res_snap = heap_snap;
        }
        for (int32_t i = 0; i < u_cnt; ++i) {
            int32_t e = u_ex[i];
            res_snap[i] = res_l[e];
            if (!res_l[e]) l_misses++;
        }
        stats_io[1] += l_misses;

        int64_t cap = capacities[l];
        if (l_misses > 0 && cap > 0) {
            int64_t cur_rc = res_count[l];
            int64_t add_n = l_misses < cap ? l_misses : cap;
            int64_t need_evict = cur_rc + add_n - cap;
            if (need_evict > 0) {
                int32_t n_res = 0;
                for (int32_t e = 0; e < n_experts; ++e) if (res_l[e]) n_res++;
                int32_t k_ev = (int32_t)need_evict;
                if (k_ev > n_res) k_ev = n_res;
                if (k_ev > 0 && n_res > 0) {
                    int32_t *victims = (int32_t *)malloc((size_t)k_ev * sizeof(int32_t));
                    int32_t n_vic = 0;
                    if (victims) {
                        _pick_evict_victims(
                            n_experts, l, t_step, k_ev,
                            res_l, lu_l, crf_l, pin_l,
                            (float)miss_ema_short[l], (float)miss_ema_long[l],
                            switch_miss_ratio, lrfu_gamma, switch_gamma,
                            clique_evict_weight, switch_boost_mult, kappa,
                            n_h1, top_b, h1_ids, h1_w, h1_row_w, act_fast,
                            victims, &n_vic
                        );
                        for (int32_t k = 0; k < n_vic; ++k) {
                            int32_t vic = victims[k];
                            if (vic >= 0 && vic < n_experts) {
                                res_l[vic] = 0;
                                pend_l[vic] = -1;
                                stats_io[5] += 1;
                            }
                        }
                        free(victims);
                    }
                }
            }
            int32_t start_i = l_misses > cap ? l_misses - (int32_t)cap : 0;
            int32_t m_seen = 0;
            for (int32_t i = 0; i < u_cnt; ++i) if (!res_snap[i]) { if (m_seen >= start_i) res_l[u_ex[i]] = 1; m_seen++; }
            int64_t rc_new = 0;
            for (int32_t e = 0; e < n_experts; ++e) if (res_l[e]) rc_new++;
            res_count[l] = rc_new;
        }

        for (int32_t i = 0; i < u_cnt; ++i) {
            int32_t e = u_ex[i];
            if (res_snap[i]) {
                if (pin_l[e] == t_step) stats_io[3] += 1;
                int32_t pts = pend_l[e];
                if (pts >= 0 && (t_step - pts) <= pf_window_horizon) { stats_io[4] += 1; pend_l[e] = -1; }
            }
            int32_t lu = lu_l[e];
            int32_t dt = (lu >= 0 && t_step > lu) ? (t_step - lu) : 0;
            crf_l[e] = (float)((double)crf_l[e] * pow((double)lrfu_gamma, (double)dt) + 1.0);
            lu_l[e] = t_step;
            af_l[e] += 1.0f;
        }

        double l_mr = (double)l_misses / (double)(u_cnt > 1 ? u_cnt : 1);
        double prev_short = miss_ema_short[l];
        miss_ema_short[l] = 0.80 * miss_ema_short[l] + 0.20 * l_mr;
        miss_ema_long[l] = 0.985 * miss_ema_long[l] + 0.015 * l_mr;
        double thresh = (double)switch_miss_ratio * (miss_ema_long[l] > 0.02 ? miss_ema_long[l] : 0.02);
        if (prev_short <= thresh && miss_ema_short[l] > thresh) stats_io[6] += 1;

        for (int32_t h = 1; h <= 2; ++h) {
            int32_t n_h = (h == 1) ? n_h1 : n_h2;
            if (l >= h && n_h > 0) {
                int32_t src_l = l - h;
                int32_t p_cnt = layer_counts[src_l];
                const int32_t *p_raw = layer_experts + (int64_t)src_l * max_experts_per_layer;
                if (p_cnt > 0 && u_cnt > 0) {
                    int32_t *p_u = (int32_t *)malloc((size_t)p_cnt * sizeof(int32_t));
                    int32_t p_uc = 0;
                    if (p_u) {
                        for (int32_t i = 0; i < p_cnt; ++i) {
                            int32_t e = p_raw[i];
                            if (e < 0 || e >= n_experts) continue;
                            int32_t dup = 0;
                            for (int32_t j = 0; j < p_uc; ++j) if (p_u[j] == e) { dup = 1; break; }
                            if (!dup) p_u[p_uc++] = e;
                        }
                        if (p_uc > 0) {
                            int16_t *ids_l = ((h == 1) ? h1_ids : h2_ids) + (int64_t)src_l * n_experts * top_b;
                            float *w_l = ((h == 1) ? h1_w : h2_w) + (int64_t)src_l * n_experts * top_b;
                            float *rw_l = ((h == 1) ? h1_row_w : h2_row_w) + (int64_t)src_l * n_experts;
                            int32_t *ts_l = ((h == 1) ? h1_row_ts : h2_row_ts) + (int64_t)src_l * n_experts;
                            for (int32_t ki = 0; ki < p_uc; ++ki) {
                                int32_t s_e = p_u[ki];
                                rw_l[s_e] = rw_l[s_e] * edge_decay + 1.0f;
                                ts_l[s_e] = t_step;
                                int16_t *r_ids = ids_l + (int64_t)s_e * top_b;
                                float *r_ws = w_l + (int64_t)s_e * top_b;
                                for (int32_t slot = 0; slot < top_b; ++slot) r_ws[slot] *= edge_decay;
                                for (int32_t di = 0; di < u_cnt; ++di) {
                                    int32_t d_e = u_ex[di];
                                    int32_t hit = -1;
                                    for (int32_t slot = 0; slot < top_b; ++slot) if ((int32_t)r_ids[slot] == d_e) { hit = slot; break; }
                                    if (hit >= 0) { r_ws[hit] += 1.0f; continue; }
                                    int32_t empty = -1;
                                    for (int32_t slot = 0; slot < top_b; ++slot) if (r_ids[slot] < 0) { empty = slot; break; }
                                    if (empty >= 0) { r_ids[empty] = (int16_t)d_e; r_ws[empty] = 1.0f; continue; }
                                    int32_t min_s = 0;
                                    for (int32_t slot = 1; slot < top_b; ++slot) if (r_ws[slot] < r_ws[min_s]) min_s = slot;
                                    if (r_ws[min_s] <= 1.0f) { r_ids[min_s] = (int16_t)d_e; r_ws[min_s] = 1.0f; } else { r_ws[min_s] -= 0.5f; }
                                }
                            }
                        }
                        free(p_u);
                    }
                }
            }
        }

        if (l + 1 < n_layers && prefetch_k > 0 && capacities[l + 1] > 0) {
            int32_t dst_l = l + 1;
            double *log_not = (double *)calloc((size_t)n_experts, sizeof(double));
            float *m_vec = (float *)calloc((size_t)n_experts, sizeof(float));
            if (log_not && m_vec) {
                if (n_h1 > 0) {
                    const int16_t *ids_l = h1_ids + (int64_t)l * n_experts * top_b;
                    const float *w_l = h1_w + (int64_t)l * n_experts * top_b;
                    const float *rw_l = h1_row_w + (int64_t)l * n_experts;
                    for (int32_t ki = 0; ki < u_cnt; ++ki) {
                        int32_t s_e = u_ex[ki]; float rw = rw_l[s_e]; if (rw <= 1e-9f) continue;
                        float denom = rw + kappa;
                        const int16_t *r_ids = ids_l + (int64_t)s_e * top_b;
                        const float *r_ws = w_l + (int64_t)s_e * top_b;
                        for (int32_t slot = 0; slot < top_b; ++slot) {
                            int16_t d = r_ids[slot]; if (d < 0 || d >= n_experts) continue;
                            float p_u = r_ws[slot] / denom;
                            if (p_u > 1e-6f) log_not[d] += log(1.0 - (p_u < 0.999f ? (double)p_u : 0.999));
                        }
                    }
                }
                for (int32_t d = 0; d < n_experts; ++d) if (log_not[d] < 0.0) m_vec[d] = (float)(1.0 - exp(log_not[d]));
                if (n_h2 > 0 && l >= 1 && horizon2_weight > 0.0f) {
                    int32_t src_l = l - 1;
                    int32_t p2_cnt = layer_counts[src_l];
                    const int32_t *p2_raw = layer_experts + (int64_t)src_l * max_experts_per_layer;
                    double *log_not2 = (double *)calloc((size_t)n_experts, sizeof(double));
                    if (log_not2) {
                        const int16_t *ids2 = h2_ids + (int64_t)src_l * n_experts * top_b;
                        const float *w2 = h2_w + (int64_t)src_l * n_experts * top_b;
                        const float *rw2 = h2_row_w + (int64_t)src_l * n_experts;
                        for (int32_t ki = 0; ki < p2_cnt; ++ki) {
                            int32_t s_e = p2_raw[ki]; if (s_e < 0 || s_e >= n_experts) continue;
                            int32_t dup = 0;
                            for (int32_t pj = 0; pj < ki; ++pj) if (p2_raw[pj] == s_e) { dup = 1; break; }
                            if (dup) continue;
                            float rw = rw2[s_e]; if (rw <= 1e-9f) continue;
                            float denom = rw + kappa;
                            const int16_t *r_ids = ids2 + (int64_t)s_e * top_b;
                            const float *r_ws = w2 + (int64_t)s_e * top_b;
                            for (int32_t slot = 0; slot < top_b; ++slot) {
                                int16_t d = r_ids[slot]; if (d < 0 || d >= n_experts) continue;
                                float p_u = r_ws[slot] / denom;
                                if (p_u > 1e-6f) log_not2[d] += log(1.0 - (p_u < 0.999f ? (double)p_u : 0.999));
                            }
                        }
                        for (int32_t d = 0; d < n_experts; ++d) {
                            if (log_not2[d] < 0.0) m_vec[d] = (float)(1.0 - (1.0 - (double)m_vec[d]) * (1.0 - (double)horizon2_weight * (1.0 - exp(log_not2[d]))));
                        }
                        free(log_not2);
                    }
                }
                float *scores = m_vec;
                float *zs_norm = NULL;
                if (has_zeroshot && zeroshot_scores) {
                    const float *zs = zeroshot_scores + (int64_t)dst_l * n_experts;
                    float z_lo = zs[0], z_hi = zs[0];
                    for (int32_t d = 1; d < n_experts; ++d) { if (zs[d] < z_lo) z_lo = zs[d]; if (zs[d] > z_hi) z_hi = zs[d]; }
                    float span = z_hi - z_lo; if (span < 1e-6f) span = 1e-6f;
                    zs_norm = (float *)malloc((size_t)n_experts * sizeof(float));
                    if (zs_norm) { for (int32_t d = 0; d < n_experts; ++d) zs_norm[d] = 0.55f * ((zs[d] - z_lo) / span) + 0.45f * m_vec[d]; scores = zs_norm; }
                }
                uint8_t *dst_res = resident + (int64_t)dst_l * n_experts;
                int64_t *dst_rc = res_count + dst_l;
                int32_t *dst_pin = pf_pin_step + (int64_t)dst_l * n_experts;
                int32_t *dst_pend = pf_pending_step + (int64_t)dst_l * n_experts;
                int64_t dst_cap = capacities[dst_l];
                int32_t k_eff = prefetch_k < n_experts ? prefetch_k : n_experts;
                int32_t pf_cnt = 0;
                uint8_t *used_cand = (uint8_t *)calloc((size_t)n_experts, 1);
                if (used_cand) {
                    for (int32_t k = 0; k < k_eff; ++k) {
                        int32_t best_d = -1; float best_sc = -1e30f;
                        for (int32_t d = 0; d < n_experts; ++d) {
                            if (used_cand[d]) continue;
                            float sc = dst_res[d] ? -1.0f : scores[d];
                            if (sc > best_sc) { best_sc = sc; best_d = d; }
                        }
                        if (best_d >= 0 && best_sc >= prefetch_threshold) {
                            used_cand[best_d] = 1;
                            if (!dst_res[best_d] && dst_cap > 0) {
                                if (*dst_rc >= dst_cap) {
                                    int32_t vic = _pick_evict_victim(
                                        n_experts, dst_l, t_step,
                                        dst_res, last_used + (int64_t)dst_l * n_experts,
                                        crf + (int64_t)dst_l * n_experts, dst_pin,
                                        (float)miss_ema_short[dst_l], (float)miss_ema_long[dst_l],
                                        switch_miss_ratio, lrfu_gamma, switch_gamma,
                                        clique_evict_weight, switch_boost_mult, kappa,
                                        n_h1, top_b, h1_ids, h1_w, h1_row_w, act_fast
                                    );
                                    if (vic >= 0) { dst_res[vic] = 0; dst_pend[vic] = -1; *dst_rc -= 1; stats_io[5] += 1; }
                                }
                                dst_res[best_d] = 1; *dst_rc += 1; dst_pin[best_d] = t_step; dst_pend[best_d] = t_step; stats_io[2] += 1;
                                if (out_prefetched_ids && pf_cnt < prefetch_k) out_prefetched_ids[(int64_t)dst_l * prefetch_k + pf_cnt] = best_d;
                                pf_cnt++;
                            }
                        }
                    }
                    free(used_cand);
                }
                free(zs_norm); free(m_vec);
                if (out_prefetched_counts) out_prefetched_counts[dst_l] = pf_cnt;
            }
            free(log_not);
        }
        if (!stack_buf) free(heap_ex);
        if (heap_snap) free(heap_snap);
    }
}

LR_EXPORT void fast_elastic_topk_f32(
    int32_t nb,
    int32_t ne,
    int32_t topk,
    int32_t k_min,
    int32_t rank0_protected,
    int32_t allow_drop,
    int32_t allow_substitute,
    int32_t batch_union,
    int32_t has_sim,
    double a_l,
    double p_exp,
    double lam_ssd,
    double lam_ram,
    double drop_dist_scale,
    double sub_score_w,
    double sub_sim_w,
    double max_drop_w,
    double route_scale,
    const float *scores,
    const float *eff,
    const float *exact_norm_w,
    const uint32_t *exact_idx,
    const uint8_t *res_mask,
    const float *gates,
    const float *sim_matrix,
    uint32_t *out_idx,
    float *out_w,
    int8_t *out_actions,
    uint8_t *out_active,
    double *out_dist,
    int32_t *out_stats
) {
    if (nb <= 0 || ne <= 0 || topk <= 0) return;
    if (topk > ne) topk = ne;
    int64_t nbt = (int64_t)nb * topk;
    int32_t *committed = (int32_t *)calloc((size_t)ne, sizeof(int32_t));
    int32_t *comm_res_list = (int32_t *)malloc((size_t)ne * sizeof(int32_t));
    if (!committed || !comm_res_list) { free(committed); free(comm_res_list); return; }

    for (int64_t i = 0; i < nbt; ++i) {
        out_idx[i] = exact_idx[i];
        out_actions[i] = 0;
        out_active[i] = 1;
        out_dist[i] = 0.0;
    }

    int32_t n_kept = 0, n_sub = 0, n_drop = 0, free_rides = 0;
    double total_dist = 0.0;

    if (lam_ssd <= 0.0 && lam_ram <= 0.0) {
        for (int32_t b = 0; b < nb; ++b) {
            double sum = 1e-20;
            for (int32_t r = 0; r < topk; ++r) sum += (double)scores[(int64_t)b * ne + exact_idx[(int64_t)b * topk + r]];
            double scale = route_scale / sum;
            for (int32_t r = 0; r < topk; ++r) {
                out_w[(int64_t)b * topk + r] = (float)((double)scores[(int64_t)b * ne + exact_idx[(int64_t)b * topk + r]] * scale);
            }
        }
        out_stats[0] = nbt; out_stats[1] = 0; out_stats[2] = 0; out_stats[3] = 0;
        free(committed); free(comm_res_list);
        return;
    }

    /* Rank 0 */
    for (int32_t b = 0; b < nb; ++b) {
        const float *eff_b = eff + (int64_t)b * ne;
        uint32_t e0 = exact_idx[(int64_t)b * topk];
        if (res_mask[e0] || rank0_protected || !allow_substitute) {
            committed[e0] = 1;
        } else {
            double g = gates[b] > 1e-4 ? (double)gates[b] : 1e-4;
            double inv_g = 1.0 / g;
            int32_t best_e = -1;
            float best_val = -INFINITY;
            for (int32_t e = 0; e < ne; ++e) {
                if (res_mask[e] && (uint32_t)e != e0 && eff_b[e] > best_val) { best_val = eff_b[e]; best_e = e; }
            }
            if (best_e >= 0) {
                double s_gap = (double)eff_b[e0] - (double)best_val;
                if (s_gap < 0.0) s_gap = 0.0;
                double sim = 0.25;
                if (has_sim && sim_matrix) {
                    sim = (double)sim_matrix[(int64_t)e0 * ne + best_e];
                    if (sim < 0.0) sim = 0.0; else if (sim > 1.0) sim = 1.0;
                }
                double mag = sub_score_w * s_gap + sub_sim_w * (double)exact_norm_w[(int64_t)b * topk] * (1.0 - sim);
                double d_sub = a_l * inv_g * pow(mag, p_exp);
                double c_sub = d_sub + (committed[best_e] ? 0.0 : lam_ram);
                double c_keep = committed[e0] ? 0.0 : (lam_ram + lam_ssd);
                if (c_sub < c_keep) {
                    out_idx[(int64_t)b * topk] = (uint32_t)best_e;
                    out_actions[(int64_t)b * topk] = 1;
                    out_dist[(int64_t)b * topk] = d_sub;
                    committed[best_e] = 1;
                    continue;
                }
            }
            committed[e0] = 1;
        }
    }

    /* Ranks 1..topk-1 */
    for (int32_t r = 1; r < topk; ++r) {
        int32_t can_drop = allow_drop && (r >= k_min);
        for (int32_t b = 0; b < nb; ++b) {
            const float *eff_b = eff + (int64_t)b * ne;
            uint32_t e_orig = exact_idx[(int64_t)b * topk + r];
            double w_r = (double)exact_norm_w[(int64_t)b * topk + r];
            double g = gates[b] > 1e-4 ? (double)gates[b] : 1e-4;
            double inv_g = 1.0 / g;
            int32_t in_u = committed[e_orig];
            double c_keep = in_u ? 0.0 : (lam_ram + (res_mask[e_orig] ? 0.0 : lam_ssd));
            double c_sub = INFINITY, sub_dist = 0.0;
            int32_t sub_e = -1;
            if (allow_substitute && !in_u) {
                int32_t best_e = -1;
                float best_val = -INFINITY;
                for (int32_t e = 0; e < ne; ++e) {
                    if (!res_mask[e] || (uint32_t)e == e_orig) continue;
                    int32_t used = 0;
                    for (int32_t k = 0; k < r; ++k) {
                        if (out_active[(int64_t)b * topk + k] && out_idx[(int64_t)b * topk + k] == (uint32_t)e) { used = 1; break; }
                    }
                    if (!used && eff_b[e] > best_val) { best_val = eff_b[e]; best_e = e; }
                }
                if (best_e >= 0) {
                    double s_gap = (double)eff_b[e_orig] - (double)best_val;
                    if (s_gap < 0.0) s_gap = 0.0;
                    double sim = 0.25;
                    if (has_sim && sim_matrix) {
                        sim = (double)sim_matrix[(int64_t)e_orig * ne + best_e];
                        if (sim < 0.0) sim = 0.0; else if (sim > 1.0) sim = 1.0;
                    }
                    double mag = sub_score_w * s_gap + sub_sim_w * w_r * (1.0 - sim);
                    sub_dist = a_l * inv_g * pow(mag, p_exp);
                    c_sub = sub_dist + (committed[best_e] ? 0.0 : lam_ram);
                    sub_e = best_e;
                }
                for (int32_t e = 0; e < ne; ++e) {
                    if (!committed[e] || !res_mask[e] || (uint32_t)e == e_orig) continue;
                    int32_t used = 0;
                    for (int32_t k = 0; k < r; ++k) {
                        if (out_active[(int64_t)b * topk + k] && out_idx[(int64_t)b * topk + k] == (uint32_t)e) { used = 1; break; }
                    }
                    if (used) continue;
                    double s_gap = (double)eff_b[e_orig] - (double)eff_b[e];
                    if (s_gap < 0.0) s_gap = 0.0;
                    double sim = 0.25;
                    if (has_sim && sim_matrix) {
                        sim = (double)sim_matrix[(int64_t)e_orig * ne + e];
                        if (sim < 0.0) sim = 0.0; else if (sim > 1.0) sim = 1.0;
                    }
                    double mag = sub_score_w * s_gap + sub_sim_w * w_r * (1.0 - sim);
                    double ce_dist = a_l * inv_g * pow(mag, p_exp);
                    if (ce_dist < c_sub) { c_sub = sub_dist = ce_dist; sub_e = e; }
                }
            }
            double drop_dist = a_l * inv_g * pow(drop_dist_scale * w_r, p_exp);
            double c_drop = (can_drop && w_r <= max_drop_w) ? drop_dist : INFINITY;
            if (c_keep <= c_sub && c_keep <= c_drop) {
                committed[e_orig] = 1;
            } else if (c_drop <= c_sub) {
                out_idx[(int64_t)b * topk + r] = out_idx[(int64_t)b * topk];
                out_actions[(int64_t)b * topk + r] = 2;
                out_active[(int64_t)b * topk + r] = 0;
                out_dist[(int64_t)b * topk + r] = drop_dist;
            } else {
                out_idx[(int64_t)b * topk + r] = (uint32_t)sub_e;
                out_actions[(int64_t)b * topk + r] = 1;
                out_dist[(int64_t)b * topk + r] = sub_dist;
                committed[(uint32_t)sub_e] = 1;
            }
        }
    }

    if (batch_union && nb > 1) {
        for (int32_t b = 0; b < nb; ++b) {
            for (int32_t r = 0; r < topk; ++r) {
                if (out_actions[(int64_t)b * topk + r] != 0) {
                    uint32_t e_orig = exact_idx[(int64_t)b * topk + r];
                    if (!committed[e_orig]) continue;
                    int32_t used = 0;
                    for (int32_t k = 0; k < topk; ++k) {
                        if (out_active[(int64_t)b * topk + k] && out_idx[(int64_t)b * topk + k] == e_orig) { used = 1; break; }
                    }
                    if (!used) {
                        out_idx[(int64_t)b * topk + r] = e_orig;
                        out_actions[(int64_t)b * topk + r] = 0;
                        out_active[(int64_t)b * topk + r] = 1;
                        out_dist[(int64_t)b * topk + r] = 0.0;
                        free_rides++;
                    }
                }
            }
        }
    }

    for (int32_t b = 0; b < nb; ++b) {
        double sum = 1e-20;
        for (int32_t r = 0; r < topk; ++r) {
            int64_t off = (int64_t)b * topk + r;
            int8_t act = out_actions[off];
            if (act == 0) n_kept++; else if (act == 1) n_sub++; else n_drop++;
            total_dist += out_dist[off];
            if (out_active[off]) sum += (double)scores[(int64_t)b * ne + out_idx[off]];
        }
        double scale = route_scale / sum;
        for (int32_t r = 0; r < topk; ++r) {
            int64_t off = (int64_t)b * topk + r;
            out_w[off] = out_active[off] ? (float)((double)scores[(int64_t)b * ne + out_idx[off]] * scale) : 0.0f;
        }
    }
    out_stats[0] = n_kept; out_stats[1] = n_sub; out_stats[2] = n_drop; out_stats[3] = free_rides;
    memcpy(out_stats + 4, &total_dist, sizeof(double));
    free(committed); free(comm_res_list);
}

LR_EXPORT void fast_elastic_topk_full_f32(
    int32_t nb,
    int32_t ne,
    int32_t topk,
    int32_t k_min,
    int32_t rank0_protected,
    int32_t allow_drop,
    int32_t allow_substitute,
    int32_t batch_union,
    int32_t has_sim,
    int32_t has_bias,
    int32_t use_entropy_gate,
    double entropy_inv_temp,
    double entropy_g_min,
    double entropy_eta,
    double a_l,
    double p_exp,
    double lam_ssd,
    double lam_ram,
    double drop_dist_scale,
    double sub_score_w,
    double sub_sim_w,
    double max_drop_w,
    double route_scale,
    const float *scores,
    const float *bias,
    const uint8_t *res_mask,
    const float *sim_matrix,
    uint32_t *out_idx,
    float *out_w,
    int8_t *out_actions,
    uint8_t *out_active,
    double *out_dist,
    int32_t *out_stats
) {
    if (nb <= 0 || ne <= 0 || topk <= 0) return;
    if (topk > ne) topk = ne;
    int64_t nbt = (int64_t)nb * topk;
    int64_t nbe = (int64_t)nb * ne;

    float *eff = (float *)malloc((size_t)nbe * sizeof(float));
    uint32_t *exact_idx = (uint32_t *)malloc((size_t)nbt * sizeof(uint32_t));
    float *exact_norm_w = (float *)malloc((size_t)nbt * sizeof(float));
    float *gates = (float *)malloc((size_t)nb * sizeof(float));
    if (!eff || !exact_idx || !exact_norm_w || !gates) {
        free(eff); free(exact_idx); free(exact_norm_w); free(gates);
        return;
    }

    double log_ne = (ne > 1) ? log((double)ne) : 1.0;
    for (int32_t b = 0; b < nb; ++b) {
        const float *sc_b = scores + (int64_t)b * ne;
        float *eff_b = eff + (int64_t)b * ne;
        float max_eff = -INFINITY;
        for (int32_t e = 0; e < ne; ++e) {
            float v = sc_b[e] + (has_bias && bias ? bias[e] : 0.0f);
            eff_b[e] = v;
            if (v > max_eff) max_eff = v;
        }

        int32_t k_lim = topk < 64 ? topk : 64;
        float top_v[64];
        uint32_t top_i[64];
        int32_t cur_k = 0;
        for (int32_t e = 0; e < ne; ++e) {
            float v = eff_b[e];
            if (cur_k < k_lim) {
                int32_t pos = cur_k;
                while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                top_v[pos] = v; top_i[pos] = (uint32_t)e; ++cur_k;
            } else if (v > top_v[k_lim - 1]) {
                int32_t pos = k_lim - 1;
                while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                top_v[pos] = v; top_i[pos] = (uint32_t)e;
            }
        }
        uint32_t *ex_row = exact_idx + (int64_t)b * topk;
        float *ew_row = exact_norm_w + (int64_t)b * topk;
        double w_sum = 1e-20;
        for (int32_t r = 0; r < topk; ++r) {
            uint32_t ei = (r < cur_k) ? top_i[r] : 0u;
            ex_row[r] = ei;
            double w = (double)sc_b[ei];
            ew_row[r] = (float)w;
            w_sum += w;
        }
        double inv_w_sum = 1.0 / w_sum;
        for (int32_t r = 0; r < topk; ++r) ew_row[r] = (float)((double)ew_row[r] * inv_w_sum);

        if (!use_entropy_gate || ne <= 1) {
            gates[b] = 1.0f;
        } else {
            double sum_w = 1e-20, sum_wa = 0.0;
            for (int32_t e = 0; e < ne; ++e) {
                double a = ((double)eff_b[e] - (double)max_eff) * entropy_inv_temp;
                if (a < -80.0) a = -80.0;
                double w = exp(a);
                sum_w += w; sum_wa += w * a;
            }
            double ent = log(sum_w) - sum_wa / sum_w;
            double h_norm = ent / log_ne;
            if (h_norm < 0.0) h_norm = 0.0; else if (h_norm > 1.0) h_norm = 1.0;
            double base_g = 1.0 - h_norm;
            if (base_g < 1e-12) base_g = 1e-12;
            gates[b] = (float)(entropy_g_min + (1.0 - entropy_g_min) * pow(base_g, entropy_eta));
        }
    }

    uint8_t *exact_seen = (uint8_t *)calloc((size_t)ne, sizeof(uint8_t));
    int32_t exact_unique = 0, exact_cold = 0;
    if (exact_seen) {
        for (int64_t i = 0; i < nbt; ++i) {
            uint32_t e = exact_idx[i];
            if (!exact_seen[e]) { exact_seen[e] = 1; exact_unique++; if (!res_mask[e]) exact_cold++; }
        }
        free(exact_seen);
    }

    fast_elastic_topk_f32(
        nb, ne, topk, k_min, rank0_protected, allow_drop, allow_substitute,
        batch_union, has_sim, a_l, p_exp, lam_ssd, lam_ram, drop_dist_scale,
        sub_score_w, sub_sim_w, max_drop_w, route_scale,
        scores, eff, exact_norm_w, exact_idx, res_mask, gates, sim_matrix,
        out_idx, out_w, out_actions, out_active, out_dist, out_stats
    );

    uint8_t *routed_seen = (uint8_t *)calloc((size_t)ne, sizeof(uint8_t));
    int32_t routed_unique = 0, routed_cold = 0;
    if (routed_seen) {
        for (int64_t i = 0; i < nbt; ++i) {
            if (out_active[i]) {
                uint32_t e = out_idx[i];
                if (!routed_seen[e]) { routed_seen[e] = 1; routed_unique++; if (!res_mask[e]) routed_cold++; }
            }
        }
        free(routed_seen);
    }
    out_stats[6] = exact_unique; out_stats[7] = routed_unique; out_stats[8] = exact_cold; out_stats[9] = routed_cold;
    free(eff); free(exact_idx); free(exact_norm_w); free(gates);
}

LR_EXPORT void fast_dynamic_gates_union_f32(
    int32_t nb,
    int32_t ne,
    int32_t topk,
    int32_t batch_union,
    int32_t causal_batch_union,
    const float *base,
    const float *penalty,
    const uint8_t *resident,
    const float *rank_scale,
    uint32_t *out_idx
) {
    if (nb <= 0 || ne <= 0 || topk <= 0) return;
    if (topk > ne) topk = ne;
    uint8_t taken_stk[4096];
    uint8_t picked_stk[1024];
    uint8_t *taken = ((int64_t)nb * ne <= 4096) ? taken_stk : (uint8_t *)calloc((size_t)nb * ne, sizeof(uint8_t));
    uint8_t *picked = (ne <= 1024) ? picked_stk : (uint8_t *)calloc((size_t)ne, sizeof(uint8_t));
    if (!taken || !picked) {
        if (taken != taken_stk) free(taken);
        if (picked != picked_stk) free(picked);
        return;
    }
    if (taken == taken_stk) memset(taken, 0, (size_t)nb * ne);
    if (picked == picked_stk) memset(picked, 0, (size_t)ne);

    for (int32_t rank = 0; rank < topk; ++rank) {
        float rs = rank_scale[rank];
        for (int32_t b = 0; b < nb; ++b) {
            const float *base_b = base + (int64_t)b * ne;
            const float *pen_b = penalty + (int64_t)b * ne;
            uint8_t *taken_b = taken + (int64_t)b * ne;
            int32_t best_e = 0;
            float best_val = -INFINITY;
            for (int32_t e = 0; e < ne; ++e) {
                if (taken_b[e]) continue;
                float v = base_b[e] - rs * pen_b[e];
                if (v > best_val) { best_val = v; best_e = e; }
            }
            out_idx[(int64_t)b * topk + rank] = (uint32_t)best_e;
            taken_b[best_e] = 1;
        }
    }

    if (batch_union && (nb > 1 || causal_batch_union)) {
        int32_t all_hot = 1;
        for (int32_t b = 0; b < nb && all_hot; ++b) {
            for (int32_t r = 0; r < topk; ++r) {
                if (!resident[out_idx[(int64_t)b * topk + r]]) { all_hot = 0; break; }
            }
        }
        if (!all_hot) {
            int32_t k_lim = topk < 32 ? topk : 32;
            if (causal_batch_union) {
                for (int32_t b = 0; b < nb; ++b) {
                    uint8_t *taken_b = taken + (int64_t)b * ne;
                    for (int32_t e = 0; e < ne; ++e) if (taken_b[e]) picked[e] = 1;
                    const float *base_sb = base + (int64_t)b * ne;
                    uint32_t *row_out = out_idx + (int64_t)b * topk;
                    float top_v[32]; uint32_t top_i[32]; int32_t cur_k = 0;
                    for (int32_t e = 0; e < ne; ++e) {
                        if (!(picked[e] || resident[e])) continue;
                        float v = base_sb[e];
                        if (cur_k < k_lim) {
                            int32_t pos = cur_k;
                            while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                            top_v[pos] = v; top_i[pos] = (uint32_t)e; ++cur_k;
                        } else if (v > top_v[k_lim - 1]) {
                            int32_t pos = k_lim - 1;
                            while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                            top_v[pos] = v; top_i[pos] = (uint32_t)e;
                        }
                    }
                    for (int32_t r = 0; r < cur_k; ++r) row_out[r] = top_i[r];
                }
            } else {
                for (int32_t b = 0; b < nb; ++b) {
                    uint8_t *taken_b = taken + (int64_t)b * ne;
                    for (int32_t e = 0; e < ne; ++e) if (taken_b[e]) picked[e] = 1;
                }
                for (int32_t sb = 0; sb < nb; ++sb) {
                    const float *base_sb = base + (int64_t)sb * ne;
                    uint32_t *row_out = out_idx + (int64_t)sb * topk;
                    float top_v[32]; uint32_t top_i[32]; int32_t cur_k = 0;
                    for (int32_t e = 0; e < ne; ++e) {
                        if (!(picked[e] || resident[e])) continue;
                        float v = base_sb[e];
                        if (cur_k < k_lim) {
                            int32_t pos = cur_k;
                            while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                            top_v[pos] = v; top_i[pos] = (uint32_t)e; ++cur_k;
                        } else if (v > top_v[k_lim - 1]) {
                            int32_t pos = k_lim - 1;
                            while (pos > 0 && v > top_v[pos - 1]) { top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos; }
                            top_v[pos] = v; top_i[pos] = (uint32_t)e;
                        }
                    }
                    for (int32_t r = 0; r < cur_k; ++r) row_out[r] = top_i[r];
                }
            }
        }
    }
    if (taken != taken_stk) free(taken);
    if (picked != picked_stk) free(picked);
}
