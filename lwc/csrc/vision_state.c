#include "vision_kernel_support.h"

static const double tau[] = {40000,160000,640000};
enum { SCALES=3, WIDTH=3, GRID=32, BINS=1024, DEGREE=4, GLOBAL=69 };

static void graph(int32_t *neighbors) {
    for(int b=0;b<BINS;b++) {
        int row=b/GRID,col=b%GRID;
        int32_t *d=neighbors+b*DEGREE;
        d[0]=row>0?b-GRID:-1;d[1]=row+1<GRID?b+GRID:-1;
        d[2]=col>0?b-1:-1;d[3]=col+1<GRID?b+1:-1;
    }
}

static void global_scan(const int64_t *ts,const uint8_t *xy,int64_t n,int64_t start,int64_t end,double *out) {
    long double acc[GLOBAL]={0};
    long double *u=acc+6,*s=u+9,*r=s+9,*w=r+9,*v=w+9;
    int64_t prev=start;
    for(int64_t i=0;i<n;) {
        int64_t tick=ts[i], group[6]={0}, j=i;
        for(;j<n && ts[j]==tick;j++) {
            int x=xy[3*j], y=xy[3*j+1];
            group[0]++;group[1]+=x;group[2]+=y;
            group[3]+=x*x;group[4]+=y*y;group[5]+=x*y;
        }
        for(int k=0;k<6;k++) acc[k]+=(long double)group[k];
        for(int k=0;k<SCALES;k++) {
            long double age=(long double)(tick-start)/tau[k], e=expl(-age);
            long double dt=(long double)(tick-prev)/tau[k], decay=expl(-dt);
            for(int q=0;q<WIDTH;q++) {
                int index=k*WIDTH+q;
                s[index]=decay*(s[index]+dt*u[index]);
                u[index]*=decay;
            }
            for(int row=0;row<WIDTH;row++) {
                long double h=(long double)group[row];
                r[k*WIDTH+row]+=h*e;w[k*WIDTH+row]+=h*age*e;
                for(int col=0;col<WIDTH;col++)v[k*9+row*3+col]+=h*s[k*WIDTH+col];
            }
            for(int q=0;q<WIDTH;q++)u[k*WIDTH+q]+=(long double)group[q];
        }
        i=j;prev=tick;
    }
    for(int k=0;k<SCALES;k++) {
        long double dt=(long double)(end-prev)/tau[k], decay=expl(-dt);
        for(int q=0;q<WIDTH;q++) {
            int index=k*WIDTH+q;
            s[index]=decay*(s[index]+dt*u[index]);
            u[index]*=decay;
        }
    }
    for(int i=0;i<GLOBAL;i++)out[i]=(double)acc[i];
}

int gesture_state_length(void) {return GLOBAL+alpha_len(BINS,SCALES,DEGREE);}

int gesture_scan20(const int64_t *ts,const uint8_t *xy,int64_t n,int64_t start,int64_t end,double *out) {
    int32_t *bins=malloc((size_t)(n?n:1)*sizeof(*bins)), neighbors[BINS*DEGREE];
    if(!bins)return 1;
    for(int64_t i=0;i<n;i++)bins[i]=(xy[3*i+1]/4)*GRID+xy[3*i]/4;
    graph(neighbors);
    int status=alpha_local_scan(ts,bins,n,start,end,BINS,SCALES,DEGREE,neighbors,tau,out+GLOBAL);
    free(bins);
    if(!status)global_scan(ts,xy,n,start,end,out);
    return status;
}

void gesture_merge20(const double *a,const double *b,double dur_a,double dur_b,double *out) {
    const double *au=a+6,*as=au+9,*ar=as+9,*aw=ar+9,*av=aw+9;
    const double *bu=b+6,*bs=bu+9,*br=bs+9,*bw=br+9,*bv=bw+9;
    double *u=out+6,*s=u+9,*r=s+9,*w=r+9,*v=w+9;
    for(int q=0;q<6;q++)out[q]=a[q]+b[q];
    for(int k=0;k<SCALES;k++) {
        double da=dur_a/tau[k],db=dur_b/tau[k],ea=exp(-da),eb=exp(-db);
        for(int i=0;i<WIDTH;i++) {
            int p=k*WIDTH+i;
            u[p]=eb*au[p]+bu[p];s[p]=eb*(as[p]+db*au[p])+bs[p];
            r[p]=ar[p]+ea*br[p];w[p]=aw[p]+ea*(bw[p]+da*br[p]);
            for(int j=0;j<WIDTH;j++) {
                int q=k*WIDTH+j,ij=k*9+3*i+j;
                v[ij]=av[ij]+bv[ij]+bw[p]*au[q]+br[p]*as[q];
            }
        }
    }
    int32_t neighbors[BINS*DEGREE];graph(neighbors);
    alpha_local_merge(a+GLOBAL,b+GLOBAL,dur_a,dur_b,BINS,SCALES,DEGREE,neighbors,tau,out+GLOBAL);
}
