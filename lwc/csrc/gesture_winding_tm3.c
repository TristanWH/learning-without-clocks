#include <math.h>
#include <stdint.h>
#include <string.h>

enum { REGIONS = 3, SCALES = 3, FEATURES = 13 };
static const double tau[SCALES] = {18000., 60000., 180000.};

typedef struct {
    double u[3], s[3], ru[2], rs[2], wu, ws;
    double count, mass_x, mass_y, radius, radial_energy, rough, area, cubic_x, cubic_y, reversal;
} Trace;

int gesture_winding_tm3(const int64_t *times, const uint8_t *xyp, int64_t n, double *out) {
    Trace h[REGIONS][SCALES] = {{{0}}};
    int64_t last = 0;
    memset(out, 0, REGIONS*SCALES*FEATURES*sizeof(double));
    for (int64_t p = 0; p < n;) {
        int64_t tick=times[p];
        if (tick < last) return 1;
        int64_t stats[REGIONS][4]={{0}};
        do {
            int x=xyp[3*p], y=xyp[3*p+1];
            if (x>127 || y>127) return 2;
            int bucket=x<64?0:1;
            for (int k=bucket;k<REGIONS;k=REGIONS-1) {
                stats[k][0]++; stats[k][1]+=x; stats[k][2]+=y; stats[k][3]+=x*x+y*y;
                if (k==REGIONS-1) break;
            }
            ++p;
        } while (p<n && times[p]==tick);
        for (int g=0;g<REGIONS;++g) {
            for (int m=0;m<SCALES;++m) {
                Trace *z=&h[g][m]; const double dt=(tick-last)/tau[m], decay=exp(-dt);
                for (int j=0;j<3;++j) {z->s[j]=decay*(z->s[j]+dt*z->u[j]);z->u[j]*=decay;}
                for (int j=0;j<2;++j) {z->rs[j]=decay*(z->rs[j]+dt*z->ru[j]);z->ru[j]*=decay;}
                z->ws=decay*(z->ws+dt*z->wu);z->wu*=decay;
                double c=stats[g][0]; if (c==0) continue;
                double x=stats[g][1]/127.,y=stats[g][2]/127.;
                double cx=z->s[0]>1e-12?z->s[1]/z->s[0]:.5;
                double cy=z->s[0]>1e-12?z->s[2]/z->s[0]:.5;
                double rx=x-c*cx, ry=y-c*cy;
                double area=rx*z->rs[1]-ry*z->rs[0];
                z->count+=c;z->mass_x+=x;z->mass_y+=y;
                z->radius+=hypot(rx,ry);
                z->radial_energy+=(rx*rx+ry*ry)/c;
                z->rough+=stats[g][3]/(127.*127.);
                z->area+=area;z->cubic_x+=rx*z->ws;z->cubic_y+=ry*z->ws;
                z->reversal+=fmax(0,-(rx*z->rs[0]+ry*z->rs[1]));
                z->wu+=area;z->u[0]+=c;z->u[1]+=x;z->u[2]+=y;z->ru[0]+=rx;z->ru[1]+=ry;
            }
        }
        last=tick;
    }
    for(int g=0;g<REGIONS;g++) for(int m=0;m<SCALES;++m) {
        Trace *z=&h[g][m]; double n=z->count+1;
        double *a=out+(g*SCALES+m)*FEATURES;
        a[0]=log(n);a[1]=z->mass_x/n;a[2]=z->mass_y/n;a[3]=log1p(z->radius);
        a[4]=log1p(z->radial_energy);a[5]=z->rough/n;a[6]=z->s[0]/n;
        a[7]=z->s[1]/n;a[8]=z->s[2]/n;
        a[9]=asinh(z->area/n);a[10]=asinh(z->cubic_x/n);a[11]=asinh(z->cubic_y/n);a[12]=log1p(z->reversal/n);
    }
    return 0;
}
