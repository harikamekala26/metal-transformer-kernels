uint id = thread_position_in_grid.x;
uint d = id % D, row = id / D, i = row % Q;
uint h = (row / Q) % H, b = row / (Q * H);
uint base = (b * (H / RATIO) + h / RATIO) * N * D;
int end = visible_keys(lens[b], N, Q, i, CAUSAL);
float m = -INFINITY, z = 0, acc = 0;
for (int t = 0; t < end; ++t)
    m = metal::max(m, scores[row * N + t]);
for (int t = 0; t < end; ++t) {
    float w = metal::exp(scores[row * N + t] - m);
    z += w;
    acc = metal::fma(w, float(v[base + t * D + d]), acc);
}
out[id] = z > 0 ? acc / z : 0;
