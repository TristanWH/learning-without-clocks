/* Tick-ordered SHD summaries. Positions within one physical tick commute. */
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef BANDS
#error Define BANDS for the frozen corpus.
#endif
enum { B = BANDS, M = 3, K = 4, E = 3 };
static const int offsets[E] = {1, 2, 4};
static const long double scale[M] = {18000., 60000., 180000.};
typedef struct {
    long double count[B], end[M][K][B], start[M][K][B], direction[M][E][B];
} State;

int shd21_state_length(void) { return sizeof(State) / sizeof(long double); }

static void gamma4(long double gap, int m, long double *w) {
    const long double q = gap / scale[m];
    w[0] = expl(-q);
    for (int n = 1; n < K; ++n) w[n] = w[n-1] * q / n;
}

static void advance(long double *u, long double *s, int m, int64_t ticks) {
    const long double q = ticks / scale[m];
    const long double decay = expl(-q);
    *s = decay * (*s + q * *u);
    *u *= decay;
}

int shd21_scan(const int64_t *time, const int32_t *band, int64_t n,
               int64_t start, int64_t end, State *out) {
    if (end < start) return -1;
    memset(out, 0, sizeof(*out));
    long double u[M][B] = {{0}}, s[M][B] = {{0}};
    int64_t last[B];
    for (int b = 0; b < B; ++b) last[b] = start;
    for (int64_t i = 0; i < n;) {
        const int64_t tick = time[i];
        if (tick < start || tick > end || (i && tick < time[i-1])) return -2;
        int64_t seen[B] = {0};
        int touched[B], count = 0;
        while (i < n && time[i] == tick) {
            const int b = band[i++];
            if (b < 0 || b >= B) return -3;
            if (!seen[b]++) touched[count++] = b;
        }
        if (count > 1) {
            int j = 0;
            for (int b = 0; b < B; ++b) if (seen[b]) touched[j++] = b;
        }
        long double from_start[M][K], from_end[M][K];
        for (int m = 0; m < M; ++m) {
            gamma4(tick - start, m, from_start[m]);
            gamma4(end - tick, m, from_end[m]);
        }
        for (int id = 0; id < count; ++id) {
            const int b = touched[id];
            const long double mult = seen[b];
            out->count[b] += mult;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < K; ++k) {
                    out->start[m][k][b] += mult * from_start[m][k];
                    out->end[m][k][b] += mult * from_end[m][k];
                }
                for (int e = 0; e < E; ++e) {
                    const int d = offsets[e];
                    if (b - d >= 0) {
                        const int a = b - d;
                        long double uu = u[m][a], ss = s[m][a];
                        advance(&uu, &ss, m, tick - last[a]);
                        out->direction[m][e][a] += mult * ss;
                    }
                    if (b + d < B) {
                        const int a = b + d;
                        long double uu = u[m][a], ss = s[m][a];
                        advance(&uu, &ss, m, tick - last[a]);
                        out->direction[m][e][b] -= mult * ss;
                    }
                }
            }
        }
        for (int id = 0; id < count; ++id) {
            const int b = touched[id];
            for (int m = 0; m < M; ++m) {
                advance(&u[m][b], &s[m][b], m, tick - last[b]);
                u[m][b] += seen[b];
            }
            last[b] = tick;
        }
    }
    return 0;
}

void shd21_merge(const State *a, const State *b, double span_a, double span_b, State *out) {
    /* The two blocks meet at one physical boundary, even if the tick is split. */
    memset(out, 0, sizeof(*out));
    for (int f = 0; f < B; ++f) out->count[f] = a->count[f] + b->count[f];
    for (int m = 0; m < M; ++m) {
        long double ga[K], gb[K];
        gamma4(span_a, m, ga); gamma4(span_b, m, gb);
        for (int f = 0; f < B; ++f) {
            for (int k = 0; k < K; ++k) {
                long double end = b->end[m][k][f], start = a->start[m][k][f];
                for (int j = 0; j <= k; ++j) {
                    end += gb[k-j] * a->end[m][j][f];
                    start += ga[k-j] * b->start[m][j][f];
                }
                out->end[m][k][f] = end;
                out->start[m][k][f] = start;
            }
            for (int e = 0; e < E; ++e) {
                const int g = f + offsets[e];
                if (g >= B) continue;
                const long double forward = a->end[m][1][f] * b->start[m][0][g]
                                     + a->end[m][0][f] * b->start[m][1][g];
                const long double reverse = a->end[m][1][g] * b->start[m][0][f]
                                     + a->end[m][0][g] * b->start[m][1][f];
                out->direction[m][e][f] = a->direction[m][e][f] + b->direction[m][e][f] + forward-reverse;
            }
        }
    }
}
