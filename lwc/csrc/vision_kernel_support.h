/* Continuous causal alpha summaries on a fixed neighborhood graph. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int alpha_len(int bins, int scales, int degree) {
    return bins + scales*bins*(4+degree);
}

static inline void drift(double *u,double *s,int at,double dt,double tau) {
    double d=dt/tau, e=exp(-d), prev=u[at];
    u[at]=e*prev;
    s[at]=e*(s[at]+d*prev);
}

static int ascending(const void *a, const void *b) {
    int x=*(const int*)a,y=*(const int*)b;
    return (x>y)-(x<y);
}

static int alpha_local_scan(const int64_t *ts,const int32_t *bin,int64_t n,
      int64_t start,int64_t end,int bins,int scales,int degree,const int32_t *neighbors,
      const double *tau,double *out) {
    int width=bins*scales;
    memset(out,0,(size_t)alpha_len(bins,scales,degree)*sizeof(*out));
    double *u=out+bins,*s=u+width,*r=s+width,*w=r+width,*v=w+width;
    int64_t *last=malloc(bins*sizeof(*last));
    int *counts=calloc(bins,sizeof(*counts)), *active=malloc(bins*sizeof(*active));
    if (!last || !counts || !active) {free(last);free(counts);free(active);return 1;}
    for(int b=0;b<bins;b++)last[b]=start;
    int result=0;
    for(int64_t i=0;i<n;) {
        int64_t tick=ts[i], j=i;
        if(tick<start || tick>end || (i && tick<ts[i-1])) {result=2;goto finish;}
        int nactive=0;
        for(;j<n && ts[j]==tick;j++) {
            int b=bin[j];
            if(b<0 || b>=bins) {result=3;goto finish;}
            if(!counts[b]++) active[nactive++]=b;
        }
        if(nactive>1) qsort(active,nactive,sizeof(*active),ascending);
        for(int a=0;a<nactive;a++) {
            int b=active[a];
            for(int d=-1;d<degree;d++) {
                int other=d<0?b:neighbors[b*degree+d];
                if(other<0 || last[other]==tick)continue;
                for(int k=0;k<scales;k++)
                    drift(u,s,k*bins+other,(double)(tick-last[other]),tau[k]);
                last[other]=tick;
            }
        }
        for(int a=0;a<nactive;a++) {
            int b=active[a];
            double hits=counts[b];
            out[b]+=hits;
            for(int k=0;k<scales;k++) {
                int pos=k*bins+b;
                double d=(double)(tick-start)/tau[k], e=exp(-d);
                r[pos]+=hits*e;
                w[pos]+=hits*d*e;
                for(int d0=0;d0<degree;d0++) {
                    int other=neighbors[b*degree+d0];
                    if(other>=0) v[pos*degree+d0]+=hits*s[k*bins+other];
                }
            }
        }
        for(int a=0;a<nactive;a++) {
            int b=active[a];
            for(int k=0;k<scales;k++)u[k*bins+b]+=counts[b];
            counts[b]=0;
        }
        i=j;
    }
    for(int b=0;b<bins;b++) {
        for(int k=0;k<scales;k++) drift(u,s,k*bins+b,(double)(end-last[b]),tau[k]);
    }
finish:
    free(last);free(counts);free(active);
    return result;
}

static void alpha_local_merge(const double *a,const double *b,double d_a,double d_b,
      int bins,int scales,int degree,const int32_t *neighbors,const double *tau,double *out) {
    int width=bins*scales;
    const double *au=a+bins,*as=au+width,*ar=as+width,*aw=ar+width,*av=aw+width;
    const double *bu=b+bins,*bs=bu+width,*br=bs+width,*bw=br+width,*bv=bw+width;
    double *u=out+bins,*s=u+width,*r=s+width,*w=r+width,*v=w+width;
    for(int bb=0;bb<bins;bb++)out[bb]=a[bb]+b[bb];
    for(int k=0;k<scales;k++) {
        double da=d_a/tau[k],db=d_b/tau[k],ea=exp(-da),eb=exp(-db);
        for(int current=0;current<bins;current++) {
            int pos=k*bins+current;
            u[pos]=eb*au[pos]+bu[pos];
            s[pos]=eb*(as[pos]+db*au[pos])+bs[pos];
            r[pos]=ar[pos]+ea*br[pos];
            w[pos]=aw[pos]+ea*(bw[pos]+da*br[pos]);
            for(int d=0;d<degree;d++) {
                int other=neighbors[current*degree+d], idx=pos*degree+d;
                v[idx]=av[idx]+bv[idx];
                if(other>=0) v[idx]+=bw[pos]*au[k*bins+other]+br[pos]*as[k*bins+other];
            }
        }
    }
}
