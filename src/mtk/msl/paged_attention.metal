// One 32-lane SIMDgroup owns a query head and an interval of logical tokens.
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
uint part = row % SPLITS;
uint head = (row / SPLITS) % HQ;
uint batch = row / (SPLITS * HQ);
uint len = lengths[batch];
uint span = (len + SPLITS - 1) / SPLITS;
uint begin = part * span;
uint end = min(begin + span, len);
constexpr uint ITEMS = D / 32;
float query[ITEMS], accum[ITEMS];
for (uint i = 0; i < ITEMS; ++i) {
    uint d = ((i / WIDTH) * 32 + lane) * WIDTH + i % WIDTH;
    query[i] = float(q[(batch * HQ + head) * D + d]) * rsqrt(float(D));
    accum[i] = 0;
}
float maximum = -INFINITY, mass = 0;
for (uint t = begin; t < end; ++t) {
    uint logical = batch * BLOCKS + t / PAGE;
    uint physical = LINEAR ? logical : uint(table[logical]);
    size_t vec = (size_t(physical * PAGE + t % PAGE) * HK + head / (HQ/HK));
    float dot = 0;
    float value[ITEMS];
    for (uint i = 0; i < ITEMS; i += WIDTH) {
        uint d = ((i / WIDTH) * 32 + lane) * WIDTH;
        READ_VECTOR
        for (uint j = 0; j < WIDTH; ++j) {
            dot += query[i+j] * key_components[j];
            value[i+j] = value_components[j];
        }
    }
    float score = simd_sum(dot);
    float next = max(maximum, score);
    float alpha = exp(maximum-next), beta = exp(score-next);
    mass = mass * alpha + beta;
    for (uint i=0; i<ITEMS; ++i) accum[i] = accum[i]*alpha + value[i]*beta;
    maximum = next;
}
for (uint i=0; i<ITEMS; ++i) {
    uint d = ((i / WIDTH) * 32 + lane) * WIDTH + i % WIDTH;
    out[row*D+d] = SPLITS == 1 ? (mass ? accum[i]/mass : 0.f) : accum[i];
}
WRITE_STATS
