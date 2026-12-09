uint id = thread_position_in_grid.x;
uint t = id % N, row = id / N;
uint i = row % Q, h = (row / Q) % H, b = row / (Q * H);
int end = visible_keys(lens[b], N, Q, i, CAUSAL);
if (int(t) >= end) {
    out[id] = -INFINITY;
    return;
}
uint kv = ((b * (H / RATIO) + h / RATIO) * N + t) * D;
float dot = 0;
for (int d = 0; d < D; ++d)
    dot = metal::fma(float(q[row * D + d]), float(k[kv + d]), dot);
out[id] = dot * metal::rsqrt(float(D));
