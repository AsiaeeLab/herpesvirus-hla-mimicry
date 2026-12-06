#include <stdint.h>
#include <stdlib.h>

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Bound-unbiased random integer in [0, bound) */
static inline uint32_t rand_bounded(uint64_t *state, uint32_t bound) {
    uint64_t x = splitmix64_next(state);
    return (uint32_t)(((__uint128_t)x * (__uint128_t)bound) >> 64);
}

static void insertion_sort_i32(int32_t *arr, int n) {
    for (int i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

static int cmp_i32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static inline void sort_i32(int32_t *arr, int n) {
    if (n <= 32) {
        insertion_sort_i32(arr, n);
    } else {
        qsort(arr, (size_t)n, sizeof(int32_t), cmp_i32);
    }
}

/*
 * Perform exact Strona-Carstens Curveball trades in-place on CSR sorted adjacency arrays.
 * Preserves row degrees (offsets invariant) and column degrees identically.
 */
int64_t curveball_trades_csr(
    int32_t *flat_adj,
    const int32_t *row_offsets,
    const int32_t *block_rows,
    const int32_t *block_offsets,
    const int64_t *block_trade_counts,
    int32_t n_blocks,
    uint64_t *rng_state
) {
    int64_t nontrivial = 0;
    int32_t stack_buf[4096];

    for (int32_t b = 0; b < n_blocks; ++b) {
        int64_t cnt = block_trade_counts[b];
        int32_t b_start = block_offsets[b];
        int32_t m_blk = block_offsets[b + 1] - b_start;
        if (cnt <= 0 || m_blk < 2) {
            continue;
        }
        const int32_t *blk = block_rows + b_start;
        for (int64_t t = 0; t < cnt; ++t) {
            uint32_t i1 = rand_bounded(rng_state, (uint32_t)m_blk);
            uint32_t i2 = (i1 + 1U + rand_bounded(rng_state, (uint32_t)(m_blk - 1))) % (uint32_t)m_blk;
            int32_t r1 = blk[i1];
            int32_t r2 = blk[i2];

            int32_t o1 = row_offsets[r1], len1 = row_offsets[r1 + 1] - o1;
            int32_t o2 = row_offsets[r2], len2 = row_offsets[r2 + 1] - o2;
            int32_t *s1 = flat_adj + o1;
            int32_t *s2 = flat_adj + o2;

            /* Fast path for the overwhelmingly common k1 == 1 && k2 == 1 case */
            if (len1 == 1 && len2 == 1) {
                int32_t v1 = s1[0], v2 = s2[0];
                if (v1 != v2) {
                    ++nontrivial;
                    if (splitmix64_next(rng_state) & 1ULL) {
                        s1[0] = v2;
                        s2[0] = v1;
                    }
                }
                continue;
            }

            int32_t total_cap = len1 + len2;
            int32_t *buf = (total_cap <= 2048) ? stack_buf : (int32_t *)malloc((size_t)(2 * total_cap) * sizeof(int32_t));
            int32_t *shared = buf;
            int32_t *pool = buf + total_cap;

            int32_t p1 = 0, p2 = 0, n_sh = 0, n_u1 = 0, n_pool = 0;
            while (p1 < len1 && p2 < len2) {
                int32_t a = s1[p1], c = s2[p2];
                if (a == c) {
                    shared[n_sh++] = a;
                    ++p1;
                    ++p2;
                } else if (a < c) {
                    pool[n_pool++] = a;
                    ++n_u1;
                    ++p1;
                } else {
                    pool[n_pool++] = c;
                    ++p2;
                }
            }
            while (p1 < len1) {
                pool[n_pool++] = s1[p1++];
                ++n_u1;
            }
            while (p2 < len2) {
                pool[n_pool++] = s2[p2++];
            }

            int32_t n_u2 = n_pool - n_u1;
            if (n_u1 > 0 && n_u2 > 0) {
                ++nontrivial;
                /* Partial Fisher-Yates shuffle up to n_u1 elements */
                for (int32_t k = 0; k < n_u1; ++k) {
                    uint32_t j = (uint32_t)k + rand_bounded(rng_state, (uint32_t)(n_pool - k));
                    int32_t tmp = pool[k];
                    pool[k] = pool[j];
                    pool[j] = tmp;
                }
                for (int32_t k = 0; k < n_sh; ++k) {
                    s1[k] = shared[k];
                    s2[k] = shared[k];
                }
                for (int32_t k = 0; k < n_u1; ++k) {
                    s1[n_sh + k] = pool[k];
                }
                for (int32_t k = 0; k < n_u2; ++k) {
                    s2[n_sh + k] = pool[n_u1 + k];
                }
                sort_i32(s1, len1);
                sort_i32(s2, len2);
            }

            if (buf != stack_buf) {
                free(buf);
            }
        }
    }
    return nontrivial;
}
