// The newest query is aligned to the last valid key in this batch element.
inline int visible_keys(int length, int capacity, int queries, int index, bool causal) {
    int valid = metal::clamp(length, 0, capacity);
    return causal ? metal::max(valid - queries + index + 1, 0) : valid;
}
