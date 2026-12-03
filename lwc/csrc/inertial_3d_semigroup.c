#include <math.h>
#include <stdint.h>
#include <string.h>

enum { SCALES=6, WIDTH=38, QUERIES=12 };
static const double tau[SCALES]={.04,.08,.18,.38,.85,1.8};

static double norm(const double *x) {return sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);}
static double dot(const double *x,const double *y) {return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}

int inertial_3d_semigroup(const double *t,const int32_t *kind,const double *x,int n,float *out) {
    double s[2][SCALES][2][WIDTH]={0}, gravity[2][3]={0}, past[2][3]={0}, acc[2][3]={0}, gyro[2][3]={0};
    double last_acc[2]={-1,-1},last[2]={-1,-1},previous=0;
    double activity[2]={0};
    int query=0;
    memset(out,0,2*QUERIES*SCALES*2*WIDTH*sizeof(float));
    for(int i=0;i<n;){
        double now=t[i],dt=now-previous;
        if(dt<0 || now<0 || now>5.0)return 2;
        for(int a=0;a<2;a++)for(int k=0;k<SCALES;k++){
            double q=dt/tau[k],w=exp(-q);
            for(int j=0;j<WIDTH;j++){
                s[a][k][1][j]=w*(s[a][k][1][j]+q*s[a][k][0][j]);
                s[a][k][0][j]*=w;
            }
        }
        int stop=i;
        while(stop<n && t[stop]==now)stop++;
        double local[2][WIDTH]={0},next_activity[2]={activity[0],activity[1]};
        for(int r=i;r<stop;r++){
            int k=kind[r],d=k/2,which=k%2,b=d*8;
            if(k<0||k>3)return 3;
            const double *v=x+3*r;
            if(which==0){
                memcpy(past[d],acc[d],3*sizeof(double));
                double gain=last_acc[d]<0?1:-expm1(-(now-last_acc[d])/.55);
                for(int j=0;j<3;j++){
                    gravity[d][j]+=gain*(v[j]-gravity[d][j]);
                    acc[d][j]=v[j]-gravity[d][j];
                }
                last_acc[d]=now;
            }else memcpy(gyro[d],v,3*sizeof(double));
            double g=norm(gravity[d]),a=norm(acc[d]),b0=norm(past[d]),w=norm(gyro[d]);
            double ga=g>1e-6?dot(acc[d],gravity[d])/g:0;
            double gw=g>1e-6?dot(gyro[d],gravity[d])/g:0;
            double mix=dot(acc[d],gyro[d]);
            double cross[3]={acc[d][1]*past[d][2]-acc[d][2]*past[d][1],
                acc[d][2]*past[d][0]-acc[d][0]*past[d][2],acc[d][0]*past[d][1]-acc[d][1]*past[d][0]};
            double raw[7]={g,ga,sqrt(fmax(0,a*a-ga*ga)),gw,sqrt(fmax(0,w*w-gw*gw)),asinh(mix),1};
            for(int arm=0;arm<2;arm++)for(int j=0;j<7;j++)local[arm][b+j]+=raw[j];
            local[0][b+7]+=asinh(dot(cross,gyro[d]));
            local[1][b+7]+=asinh(a*b0*w);
            if(last[1-d]>=0){
                double m=a*activity[1-d]*exp(-(now-last[1-d])/.15);
                local[0][16+d]+=asinh(m)*(d==0?1:-1);
                local[1][16+d]+=asinh(m);
                double cross_lag=dot(acc[d],past[1-d])-dot(acc[1-d],past[d]);
                double decay=exp(-(now-last[1-d])/.15);
                local[0][36+d]+=asinh(cross_lag*decay);
                local[1][36+d]+=asinh(fabs(cross_lag)*decay);
            }
            /* Raw axes enter only at events. The gravity axis uses this device's own past. */
            int base = 18 + 9*d;
            for (int arm=0; arm<2; arm++) {
                for (int j=0; j<3; j++) {
                    local[arm][base + 3*which + j] += v[j];
                    if (which==0 && g>1e-6) local[arm][base+6+j] += gravity[d][j]/g;
                }
            }
            next_activity[d]=a;
        }
        for(int r=i;r<stop;r++)last[kind[r]/2]=now;
        activity[0]=next_activity[0];activity[1]=next_activity[1];
        for(int a=0;a<2;a++)for(int k=0;k<SCALES;k++)for(int j=0;j<WIDTH;j++)s[a][k][0][j]+=local[a][j];
        while(query<QUERIES && stop*QUERIES>=(query+1)*n){
            for(int a=0;a<2;a++)for(int k=0;k<SCALES;k++)for(int d=0;d<2;d++)for(int j=0;j<WIDTH;j++){
                double normal=s[a][k][d][6]+s[a][k][d][14];
                int dest=((((a*QUERIES+query)*SCALES+k)*2+d)*WIDTH+j);
                out[dest]=(float)(s[a][k][d][j]/(1+normal));
            }
            query++;
        }
        previous=now;i=stop;
    }
    return query==QUERIES || n==0?0:4;
}
