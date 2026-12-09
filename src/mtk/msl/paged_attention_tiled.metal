// Cooperative multi-token tiled GQA decode.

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

threadgroup float shared_k[TILE * D];
threadgroup float shared_v[TILE * D];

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

for (uint base = begin; base < end; base += TILE) {

    uint count = min(uint(TILE), end - base);

    // Distribute loads across both tokens and dimensions.
    for (uint x = tid * WIDTH;
         x < count * D;
         x += RATIO * 32 * WIDTH) {

        uint local_token = x / D;
        uint d = x % D;
        uint t = base + local_token;

        uint logical = batch * BLOCKS + t / PAGE;

        uint physical = LINEAR
            ? logical : uint(table[logical]);

        size_t vec =
            size_t(physical * PAGE + t % PAGE)
            * HK + kv_head;

        READ_VECTOR

        for (uint j = 0; j < WIDTH; ++j) {
            shared_k[x+j] = key_components[j];
            shared_v[x+j] = value_components[j];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Preserve the original online-softmax update order.
    for (uint token = 0; token < count; ++token) {

        float dot = 0.f;
        float value[ITEMS];

        for (uint i = 0; i < ITEMS; ++i) {

            uint d = ((i / WIDTH) * 32 + lane)
                     * WIDTH + i % WIDTH;

            uint index = token * D + d;

            dot += query[i] * shared_k[index];
            value[i] = shared_v[index];
        }

        float score = simd_sum(dot);
        float next = max(maximum, score);

        float alpha = exp(maximum-next);
        float beta = exp(score-next);

        mass = mass * alpha + beta;

        for (uint i = 0; i < ITEMS; ++i) {
            accum[i] = accum[i] * alpha
                       + value[i] * beta;
        }

        maximum = next;
    }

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
