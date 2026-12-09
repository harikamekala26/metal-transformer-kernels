// Adjacent query rows share K/V in registers. Each lane owns D/32 features.
uint lane = thread_index_in_simdgroup, job = thread_position_in_grid.x / 32;
uint pairs = (Q + 1) / 2, head = job / pairs, i = (job % pairs) * 2;
uint b = head / H, h = head % H, row = head * Q + i;
uint base = (b * (H / RATIO) + h / RATIO) * N * D;
int end[2] = {visible_keys(lens[b], N, Q, i, CAUSAL),
              i+1 < Q ? visible_keys(lens[b], N, Q, i+1, CAUSAL) : 0};
float query[2][D/32] = {}, acc[2][D/32] = {};
float m[2] = {-INFINITY, -INFINITY}, z[2] = {};
for (int r = 0; r < 2; ++r)
    if (i+r < Q)
        for (int j = 0; j < D/32; ++j)
            query[r][j] = q[(row+r)*D + j*32 + lane];
for (int t = 0; t < metal::max(end[0], end[1]); ++t) {
    float value[D/32], dot[2] = {};
    for (int j = 0; j < D/32; ++j) {
        uint index = base + t*D + j*32 + lane;
        float key = k[index];
        value[j] = v[index];
        for (int r = 0; r < 2; ++r)
            dot[r] = metal::fma(key, query[r][j], dot[r]);
    }
    for (int r = 0; r < 2; ++r) {
        if (t >= end[r]) continue;
        float s = metal::simd_sum(dot[r]) * metal::rsqrt(float(D));
        float next_m = metal::max(m[r], s);
        float a = metal::exp(m[r] - next_m), w = metal::exp(s - next_m);
        z[r] = metal::fma(a, z[r], w);
        m[r] = next_m;
        for (int j = 0; j < D/32; ++j)
            acc[r][j] = metal::fma(w, value[j], a * acc[r][j]);
    }
}
for (int r = 0; r < 2; ++r)
    if (i+r < Q)
        for (int j = 0; j < D/32; ++j)
            out[(row+r)*D + j*32 + lane] = z[r] > 0 ? acc[r][j]/z[r] : 0;
