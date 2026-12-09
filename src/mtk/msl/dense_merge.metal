uint id = thread_position_in_grid.x, row = id / D, d = id % D;
uint base = row * S * (D + 2);
float m = -INFINITY, z = 0, acc = 0;
for (int s = 0; s < S; ++s)
    m = metal::max(m, parts[base + s * (D + 2) + D]);
for (int s = 0; s < S; ++s) {
    uint p = base + s * (D + 2);
    if (parts[p + D + 1] > 0) {
        float a = metal::exp(parts[p + D] - m);
        z = metal::fma(a, parts[p + D + 1], z);
        acc = metal::fma(a, parts[p + d], acc);
    }
}
out[id] = z > 0 ? acc / z : 0;
