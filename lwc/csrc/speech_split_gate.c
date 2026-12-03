#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef BANDS
#error Define BANDS for the approved representation.
#endif

enum { B = BANDS, S = 3, K = 4, E = 3, LOOKUP = 4096 };
static const long double scales[S] = {18000, 60000, 180000};
static const int offsets[E] = {1, 2, 4};
static _Thread_local long double lut[S][LOOKUP];
static _Thread_local int lut_ready;

static void initialize_lut(void) {
    if (lut_ready) return;
    for (int m = 0; m < S; ++m)
        for (int d = 0; d < LOOKUP; ++d) lut[m][d] = expl(-(long double)d/scales[m]);
    lut_ready = 1;
}

static void envelopes(int64_t age, long double w[S][K]) {
    int64_t rem = age % LOOKUP, block = age - rem;
    for (int m = 0; m < S; ++m) {
        long double q = age / scales[m];
        w[m][0] = (block ? expl(-(long double)block/scales[m]) : 1) * lut[m][rem];
        for (int k = 1; k < K; ++k) w[m][k] = w[m][k-1] * q / k;
    }
}

int speech_scan_stage1_fast(const int64_t *t, const int32_t *band, int64_t n,
                            int64_t begin, int64_t end, int32_t counts[B], long double *out) {
    if (begin < 0 || end < begin || n < 0 || n > INT32_MAX) return 1;
    initialize_lut();
    memset(counts, 0, B*sizeof(*counts));
    memset(out, 0, 2*S*K*B*sizeof(*out));
    int64_t previous = begin;
    for (int64_t i = 0; i < n;) {
        int64_t tick = t[i];
        if (tick < previous || tick > end) return 2;
        long double start_w[S][K], end_w[S][K];
        envelopes(tick - begin, start_w);
        envelopes(end - tick, end_w);
        int32_t hits[B] = {0}; int sites[B], ns = 0;
        do {
            int b = band[i++];
            if (b < 0 || b >= B) return 3;
            if (!hits[b]++) sites[ns++] = b;
        } while (i < n && t[i] == tick);
        for (int p = 0; p < ns; ++p) {
            int b = sites[p]; counts[b] += hits[b];
            for (int m = 0; m < S; ++m) for (int k = 0; k < K; ++k) {
                int at = (m*K+k)*B+b;
                out[at] += hits[b]*end_w[m][k];
                out[S*K*B+at] += hits[b]*start_w[m][k];
            }
        }
        previous = tick;
    }
    return 0;
}

static void drift(long double *u, long double *s, int m, int64_t ticks) {
    long double q = ticks / scales[m], decay = expl(-q);
    *s = decay * (*s + q * *u); *u *= decay;
}

int speech_scan_stage2_directed(const int64_t *t, const int32_t *band, int64_t n,
                                int64_t begin, int64_t end, long double *out) {
    if (begin < 0 || end < begin || n < 0 || n > INT32_MAX) return 1;
    memset(out, 0, S*E*B*sizeof(*out));
    int64_t last[B], previous = begin;
    for (int b = 0; b < B; ++b) last[b] = begin;
    long double u[S][B] = {{0}}, s[S][B] = {{0}};
    for (int64_t i = 0; i < n;) {
        int64_t tick = t[i];
        if (tick < previous || tick > end) return 2;
        int32_t hits[B] = {0}; int sites[B], ns = 0;
        do {
            int b = band[i++];
            if (b < 0 || b >= B) return 3;
            if (!hits[b]++) sites[ns++] = b;
        } while (i < n && t[i] == tick);
        if (ns > 1) {
            int j = 0;
            for (int b = 0; b < B; ++b) if (hits[b]) sites[j++] = b;
        }
        for (int p = 0; p < ns; ++p) {
            int b = sites[p]; long double mult = hits[b];
            for (int m = 0; m < S; ++m) for (int e = 0; e < E; ++e) {
                int lo = b-offsets[e], hi = b+offsets[e];
                if (lo >= 0) {
                    long double uu = u[m][lo], ss = s[m][lo];
                    drift(&uu, &ss, m, tick-last[lo]); out[(m*E+e)*B+lo] += mult*ss;
                }
                if (hi < B) {
                    long double uu = u[m][hi], ss = s[m][hi];
                    drift(&uu, &ss, m, tick-last[hi]); out[(m*E+e)*B+b] -= mult*ss;
                }
            }
        }
        for (int p = 0; p < ns; ++p) {
            int b = sites[p];
            for (int m = 0; m < S; ++m) {
                drift(&u[m][b], &s[m][b], m, tick-last[b]); u[m][b] += hits[b];
            }
            last[b] = tick;
        }
        previous = tick;
    }
    return 0;
}
