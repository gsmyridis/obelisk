// Ops on whole rows: gather, argmax and top-k, and sorting them by expert.

/// Copies row `indices[r]` of `table` to row `r` of `out`.
template <typename C, typename E, typename I>
static void gather(device const E* table, device const I* indices, FOR_ALL_CORES E* out, Place at) {
    constexpr uint BLOCK = 4 * LANES;
    constexpr uint BLOCKS = (C::COLS + BLOCK - 1) / BLOCK;
    for (uint task = at.first_task(); task < C::ROWS * BLOCKS; task += at.next_task()) {
        const uint row = task / BLOCKS;
        const uint first = task % BLOCKS * BLOCK + at.lane * 4;
        device const E* from = table + ulong(indices[row]) * C::COLS;
        for (uint col = first; col < min(first + 4, C::COLS); ++col) {
            out[row * C::COLS + col] = from[col];
        }
    }
}

/// Finds the largest element of each block of a row, and of equal ones the first. `words` gets the
/// bits of its value, and its column.
template <typename C, typename E>
static void argmax(device const E* logits, FOR_ALL_CORES uint* words, Place at) {
    FOR_ALL_CORES uint2* best = (FOR_ALL_CORES uint2*)words;
    for (uint task = at.first_task(); task < C::ROWS * C::BLOCKS; task += at.next_task()) {
        device const E* row = logits + task / C::BLOCKS * C::COLS;
        const uint block = task % C::BLOCKS * C::BLOCK;
        const uint end = min(block + C::BLOCK, C::COLS);
        float largest = -INFINITY;
        uint column = end;
        for (uint col = block + at.lane; col < end; col += LANES) {
            const float value = float(row[col]);
            if (value > largest) {
                largest = value;
                column = col;
            }
        }
        const float all = simd_max(largest);
        column = simd_min(largest == all ? column : end);
        // A block of minus infinities has no larger element than its first.
        if (at.lane == 0) best[task] = uint2(as_type<uint>(all), column == end ? block : column);
    }
}

/// Finds the best of the blocks of each row.
template <typename C>
static void merge_argmax(device const uint* words, FOR_ALL_CORES int* out, Place at) {
    device const uint2* best = (device const uint2*)words;
    for (uint row = at.first_task(); row < C::ROWS; row += at.next_task()) {
        float largest = -INFINITY;
        uint column = C::COLS;
        for (uint block = at.lane; block < C::BLOCKS; block += LANES) {
            const uint2 other = best[row * C::BLOCKS + block];
            const float value = as_type<float>(other.x);
            if (value > largest || (value == largest && other.y < column)) {
                largest = value;
                column = other.y;
            }
        }
        const float all = simd_max(largest);
        column = simd_min(largest == all ? column : C::COLS);
        if (at.lane == 0) out[row] = int(column);
    }
}

/// Finds the `K` largest elements of each row, the largest first and of equal ones the first, and
/// the softmax over only them.
template <typename C, typename E>
static void top_k_softmax(
    device const E* logits, FOR_ALL_CORES float* probs, FOR_ALL_CORES int* indices, Place at
) {
    for (uint row = at.first_task(); row < C::ROWS; row += at.next_task()) {
        device const E* x = logits + row * C::COLS;
        float values[C::K];
        float last = INFINITY;
        uint last_column = 0;
        float first = 0.0f, total = 0.0f;
        for (uint k = 0; k < C::K; ++k) {
            // The next one in the order of descending values and ascending columns.
            float largest = -INFINITY;
            uint column = C::COLS;
            for (uint col = at.lane; col < C::COLS; col += LANES) {
                const float value = float(x[col]);
                const bool is_left = value < last || (value == last && col > last_column);
                if ((k == 0 || is_left) && value > largest) {
                    largest = value;
                    column = col;
                }
            }
            last = simd_max(largest);
            last_column = simd_min(largest == last ? column : C::COLS);
            if (k == 0) first = last;
            values[k] = exp(last - first);
            total += values[k];
            if (at.lane == 0) indices[row * C::K + k] = int(last_column);
        }
        if (at.lane == 0) {
            for (uint k = 0; k < C::K; ++k) probs[row * C::K + k] = values[k] / total;
        }
    }
}

/// Sorts the pairs of a row and a slot by the matrix that `chosen` has for them, into groups of `SIZE` with
/// the same one. The last pair of a matrix fills up its last group, so its result is computed several times.
/// Groups that are not used have the matrix -1.
///
/// The order within a matrix changes from run to run, but no result depends on it.
template <typename C>
static void sort_pairs(
    device const int* chosen,
    FOR_ALL_CORES int* rows,
    FOR_ALL_CORES int* slots,
    FOR_ALL_CORES int* matrices,
    threadgroup float* shared,
    Place at
) {
    if (at.threadgroup_index != 0) return;
    threadgroup atomic_uint* count = (threadgroup atomic_uint*)shared;
    threadgroup atomic_uint* placed = count + C::MATRICES;
    threadgroup uint* first = (threadgroup uint*)(placed + C::MATRICES);
    const uint self = at.is_idle() ? ~0u : at.simdgroup * LANES + at.lane;
    const uint threads = at.num_simdgroups * LANES;

    for (uint m = self; m < C::MATRICES; m += threads) {
        atomic_store_explicit(&count[m], 0, memory_order_relaxed);
        atomic_store_explicit(&placed[m], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = self; pair < C::ROWS * C::SLOTS; pair += threads) {
        atomic_fetch_add_explicit(&count[chosen[pair]], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (self == 0) {
        uint group = 0;
        for (uint m = 0; m < C::MATRICES; ++m) {
            first[m] = group * C::SIZE;
            group += (atomic_load_explicit(&count[m], memory_order_relaxed) + C::SIZE - 1) / C::SIZE;
        }
        for (; group < C::GROUPS; ++group) matrices[group * C::SIZE] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = self; pair < C::ROWS * C::SLOTS; pair += threads) {
        const uint choice = chosen[pair];
        const uint place = atomic_fetch_add_explicit(&placed[choice], 1, memory_order_relaxed);
        const uint pairs = atomic_load_explicit(&count[choice], memory_order_relaxed);
        const uint end = place + 1 < pairs ? place + 1 : (pairs + C::SIZE - 1) / C::SIZE * C::SIZE;
        for (uint to = first[choice] + place; to < first[choice] + end; ++to) {
            rows[to] = pair / C::SLOTS;
            slots[to] = pair % C::SLOTS;
            matrices[to] = choice;
        }
    }
}
