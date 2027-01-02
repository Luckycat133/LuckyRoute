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
                if (seen && !seen[cid]) {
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

void fast_safeopt_predict_select(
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
