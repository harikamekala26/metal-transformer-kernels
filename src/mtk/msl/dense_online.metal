// OUT_TILE adjacent output features share each serial dot product.
uint id = thread_position_in_grid.x;
uint d = id % (D / OUT_TILE) * OUT_TILE, row = id / (D / OUT_TILE);
uint i = row % Q, h = (row / Q) % H, b = row / (Q * H);
uint base = (b * (H / RATIO) + h / RATIO) * N * D;
int end = visible_keys(lens[b], N, Q, i, CAUSAL);
float m = -INFINITY, z = 0, acc[OUT_TILE] = {};
for (int t = 0; t < end; ++t) {
    float dot = 0;
    for (int j = 0; j < D; ++j)
        dot = metal::fma(float(q[row * D + j]), float(k[base + t * D + j]), dot);
    float score = dot * metal::rsqrt(float(D));
    float next_m = metal::max(m, score);
    float a = metal::exp(m - next_m), w = metal::exp(score - next_m);
    for (int j = 0; j < OUT_TILE; ++j)
        acc[j] = metal::fma(w, float(v[base + t * D + d + j]), a * acc[j]);
    z = metal::fma(a, z, w);
    m = next_m;
}
for (int j = 0; j < OUT_TILE; ++j)
    out[row * D + d + j] = z > 0 ? acc[j] / z : 0;
