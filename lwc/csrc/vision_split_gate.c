#include "vision_state.c"

enum { LUT28 = 4096 };
static _Thread_local double lookup[SCALES][LUT28];
static _Thread_local int initialized;

static void initialize(void) {
    if (initialized) return;
    for (int k = 0; k < SCALES; ++k)
        for (int d = 0; d < LUT28; ++d) lookup[k][d] = exp(-(double)d/tau[k]);
    initialized = 1;
}

static inline double decay(int k, int64_t ticks) {
    return ticks < LUT28 ? lookup[k][ticks] : exp(-(double)ticks/tau[k]);
}

int gesture_scan_stage1_fast(const int64_t *t, const uint8_t *xy, int64_t n,
                            int64_t begin, int64_t end, int32_t *counts, double *out) {
    if (begin < 0 || end < begin || n < 0 || n > INT32_MAX) return 1;
    initialize();
    memset(counts, 0, 2*BINS*sizeof(*counts));
    memset(out, 0, 6*SCALES*BINS*sizeof(*out));
    int64_t block=-1; double anchor[2][SCALES];
    for (int64_t j = 0; j < n; ++j) {
        int64_t tick=t[j]; int x=xy[3*j], y=xy[3*j+1], p=xy[3*j+2];
        if (tick < begin || tick > end || (j && t[j-1] > tick)) return 2;
        if (x>=128 || y>=128 || p>1) return 3;
        int site=p*BINS+(y/4)*GRID+x/4;
        int64_t age=tick-begin, index=age/LUT28;
        counts[site]++;
        if (block!=index) {
            block=index;
            for (int k=0; k<SCALES; ++k) anchor[0][k]=exp(-(double)(index*LUT28)/tau[k]);
        }
        for (int k=0; k<SCALES; ++k) {
            double e=anchor[0][k]*lookup[k][age%LUT28];
            double e_end=decay(k,end-tick);
            int at=k*2*BINS+site;
            out[at]+=e;
            out[2*SCALES*BINS+at]+=e*age/tau[k];
            out[4*SCALES*BINS+at]+=e_end;
        }
    }
    return 0;
}

int gesture_scan_stage2_directed(const int64_t *t, const uint8_t *xy, int64_t n,
                                 int64_t begin, int64_t end, double *out) {
    if (begin < 0 || end < begin || n < 0 || n > INT32_MAX) return 1;
    initialize();
    memset(out,0,(9*SCALES+SCALES*BINS*DEGREE)*sizeof(*out));
    int32_t adj[BINS*DEGREE],hits[BINS]={0},touched[BINS];graph(adj);
    int64_t last[BINS],prev=begin;
    for (int b=0; b<BINS; ++b) last[b]=begin;
    double u[SCALES][BINS]={{0}},s[SCALES][BINS]={{0}};
    long double gu[SCALES][3]={{0}},gs[SCALES][3]={{0}},global[SCALES][9]={{0}};
    double *local=out+9*SCALES;
    for (int64_t i=0; i<n;) {
        int64_t tick=t[i]; if (tick<prev || tick>end) return 2;
        int count=0; int64_t moments[3]={0};
        do {
            int x=xy[3*i],y=xy[3*i+1],p=xy[3*i+2]; ++i;
            if (x>=128 || y>=128 || p>1) return 3;
            int b=(y/4)*GRID+x/4;
            if (!hits[b]++) touched[count++]=b;
            moments[0]++;moments[1]+=x;moments[2]+=y;
        } while (i<n && t[i]==tick);
        for (int k=0; k<SCALES; ++k) {
            long double q=(long double)(tick-prev)/tau[k],e=expl(-q);
            for (int a=0; a<3; ++a) {
                gs[k][a]=e*(gs[k][a]+q*gu[k][a]);gu[k][a]*=e;
            }
            for (int a=0; a<3; ++a) {
                for (int b=0; b<3; ++b) global[k][3*a+b]+=moments[a]*gs[k][b];
                gu[k][a]+=moments[a];
            }
        }
        for (int x=0; x<count; ++x) {
            int b=touched[x];
            for (int e=-1; e<DEGREE; ++e) {
                int a=e<0 ? b : adj[b*DEGREE+e];
                if (a<0 || last[a]==tick) continue;
                int64_t gap=tick-last[a];
                for (int k=0; k<SCALES; ++k) {
                    double q=(double)gap/tau[k], d=decay(k,gap);
                    s[k][a]=d*(s[k][a]+q*u[k][a]);u[k][a]*=d;
                }
                last[a]=tick;
            }
        }
        for (int x=0; x<count; ++x) {
            int b=touched[x];
            for (int k=0; k<SCALES; ++k) for (int e=0; e<DEGREE; ++e) {
                int a=adj[b*DEGREE+e];
                if (a>=0) local[(k*BINS+b)*DEGREE+e]+=hits[b]*s[k][a];
            }
        }
        for (int x=0; x<count; ++x) {
            int b=touched[x];for (int k=0; k<SCALES; ++k) u[k][b]+=hits[b];hits[b]=0;
        }
        prev=tick;
    }
    for (int k=0;k<SCALES;++k) for(int j=0;j<9;++j) out[9*k+j]=(double)global[k][j];
    return 0;
}
