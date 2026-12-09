// One SIMDgroup owns one row partition. W adjacent features form a vector load.
uint lane = thread_index_in_simdgroup;
uint job = thread_position_in_grid.x / 32;
uint split = job % S, row = job / S;
uint i = row % Q, h = (row / Q) % H, b = row / (Q * H);
uint base = (b * (H / RATIO) + h / RATIO) * N * D;
int end = visible_keys(lens[b], N, Q, i, CAUSAL);
int first = (end * int(split)) / S, last = (end * int(split + 1)) / S;
constexpr int blocks = D / (32 * W);
float query[blocks][W], acc[blocks][W] = {};
// LOAD_VECTOR is generated as a scalar/vec2/vec4 at kernel construction.
for (int j = 0; j < blocks; ++j) {
    LOAD_VECTOR(query, q, row * D, j)
}
float m = -INFINITY, z = 0;
for (int t = first; t < last; t += TILE) {
    float scores[TILE];
    int n = metal::min(int(TILE), last - t);
    for (int s = 0; s < n; ++s) {
        float dot = 0;
        for (int j = 0; j < blocks; ++j) {
            float key[blocks][W];
            LOAD_VECTOR(key, k, base + (t + s) * D, j)
            for (int f = 0; f < W; ++f)
                dot = metal::fma(query[j][f], key[j][f], dot);
        }
        scores[s] = metal::simd_sum(dot) * metal::rsqrt(float(D));
    }
    float block_max = lane < uint(n) ? scores[lane] : -INFINITY;
    float next_m = metal::max(m, metal::simd_max(block_max));
    float a = metal::exp(m - next_m);
    for (int j = 0; j < blocks; ++j)
        for (int f = 0; f < W; ++f) acc[j][f] *= a;
    for (int s = 0; s < n; ++s) {
        float w = metal::exp(scores[s] - next_m);
        scores[s] = w;
        for (int j = 0; j < blocks; ++j) {
            float value[blocks][W];
            LOAD_VECTOR(value, v, base + (t + s) * D, j)
            for (int f = 0; f < W; ++f)
                acc[j][f] = metal::fma(w, value[j][f], acc[j][f]);
        }
    }
    z = metal::fma(a, z, metal::simd_sum(lane < uint(n) ? scores[lane] : 0.f));
    m = next_m;
}
constexpr int stride = S == 1 ? D : D + 2;
for (int j = 0; j < blocks; ++j)
    for (int f = 0; f < W; ++f) {
        uint offset = job * stride + (j * 32 + lane) * W + f;
        out[offset] = S == 1 ? (z > 0 ? acc[j][f] / z : 0) : acc[j][f];
    }
if (S > 1 && lane == 0) {
    out[job * stride + D] = m;
    out[job * stride + D + 1] = z;
}
