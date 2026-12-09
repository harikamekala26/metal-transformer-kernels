
// Multiple SIMDgroups share one KV head.
uint tid = thread_position_in_threadgroup.x;
uint lane = tid % 32;
uint subgroup = tid / 32;

constexpr uint RATIO = HQ / HK;
constexpr uint ITEMS = D / 32;

uint block = threadgroup_position_in_grid.x;
uint part = block % SPLITS;
uint kv_head = (block / SPLITS) % HK;
uint batch = block / (SPLITS * HK);

uint head = kv_head * RATIO + subgroup;
uint row = (batch * HQ + head) * SPLITS + part;

uint len = lengths[batch];
uint span = (len + SPLITS - 1) / SPLITS;
uint begin = part * span;
uint end = min(begin + span, len);

threadgroup float shared_k[D];
threadgroup float shared_v[D];

float query[ITEMS], accum[ITEMS];

for (uint i = 0; i < ITEMS; ++i) {
    uint d = ((i / WIDTH) * 32 + lane)
             * WIDTH + i % WIDTH;

    query[i] = float(q[(batch * HQ + head) * D + d])
               * rsqrt(float(D));
    accum[i] = 0.f;
}

float maximum = -INFINITY;
float mass = 0.f;

for (uint t = begin; t < end; ++t) {
    uint logical = batch * BLOCKS + t / PAGE;
    uint physical = LINEAR
        ? logical : uint(table[logical]);

    size_t vec =
        size_t(physical * PAGE + t % PAGE)
        * HK + kv_head;

    // Distribute vector loads across all SIMDgroups.
    for (uint d = tid * WIDTH;
         d < D;
         d += RATIO * 32 * WIDTH) {

        READ_VECTOR

        for (uint j = 0; j < WIDTH; ++j) {
            shared_k[d+j] = key_components[j];
            shared_v[d+j] = value_components[j];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot = 0.f;
    float value[ITEMS];

    for (uint i = 0; i < ITEMS; ++i) {
        uint d = ((i / WIDTH) * 32 + lane)
                 * WIDTH + i % WIDTH;

        dot += query[i] * shared_k[d];
        value[i] = shared_v[d];
    }

    float score = simd_sum(dot);
    float next = max(maximum, score);
    float alpha = exp(maximum-next);
    float beta = exp(score-next);

    mass = mass * alpha + beta;

    for (uint i = 0; i < ITEMS; ++i) {
        accum[i] = accum[i] * alpha + value[i] * beta;
    }

    maximum = next;

    // Prevent overwriting KV before every head finishes.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint i = 0; i < ITEMS; ++i) {
    uint d = ((i / WIDTH) * 32 + lane)
             * WIDTH + i % WIDTH;

    out[row * D + d] = SPLITS == 1
        ? (mass ? accum[i] / mass : 0.f)
        : accum[i];
}

WRITE_STATS
