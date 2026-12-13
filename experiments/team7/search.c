#include <mujoco/mujoco.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>
static double gap(mjModel*m,mjData*d,int id){
 int mi=m->geom_dataid[id], start=m->mesh_vertadr[mi],n=m->mesh_vertnum[mi];
 const double *r=d->geom_xmat+id*9+6;
 double h=100;
 for(int j=0;j<n;j++){
    float* v=m->mesh_vert+(start+j)*3;
    double z=v[0]*r[0]+v[1]*r[1]+v[2]*r[2];
    if(z<h) h=z;
 }
 return h+d->geom_xpos[id*3+2];
}
static double clamp(double v,double mn,double mx){return fmin(mx,fmax(mn,v));}
void simulate(mjModel*m,mjData*start,const double *control,int batch,int n,int threads,double acc,double vmax,double *out){
 const double h=m->opt.timestep;
 int foot[]={mj_name2id(m,mjOBJ_GEOM,"left_foot_bottom_tpu"),mj_name2id(m,mjOBJ_GEOM,"right_foot_bottom_tpu")};
 int floor=mj_name2id(m,mjOBJ_GEOM,"floor"),imu=mj_name2id(m,mjOBJ_SITE,"imu");
 double mass=mj_getTotalmass(m)*9.81;
 #pragma omp parallel num_threads(threads)
 {
 mjData*d=mj_makeData(m);
 #pragma omp for schedule(dynamic,1)
 for(int b=0;b<batch;b++){
   mj_copyData(d,m,start);
   double velocity[10]={0};
   for(int t=0;t<n;t++){
     const double *dest=control+(b*n+t)*10;
     for(int i=0;i<10;i++){
       for(int j=0;j<10;j++){
         double e=dest[j]-d->ctrl[j],dv=acc*h;
         double target=copysign(fmin(vmax,sqrt(2*acc*fabs(e)+dv*dv/4)-dv/2),e);
         velocity[j]+=clamp(target-velocity[j],-dv,dv);
         d->ctrl[j]+=h*velocity[j];
       }
       mj_step(m,d);
     }
     mj_forward(m,d);
     double *y=out+(b*n+t)*18;
     y[0]=gap(m,d,foot[0]);y[1]=gap(m,d,foot[1]);
     for(int k=0;k<d->ncon;k++){
       const mjContact*c=d->contact+k;
       int f=c->geom[0]==floor?c->geom[1]:c->geom[1]==floor?c->geom[0]:-1;
       if(c->dist<=0&&(f==foot[0]||f==foot[1])){
         double w[6];
         mj_contactForce(m,d,k,w);
         y[2+(f==foot[1])]+=fmax(0,w[0])/mass;
       }
     }
     y[4]=d->qpos[0]-start->qpos[0]; y[5]=d->qpos[1]-start->qpos[1];
     const double*r=d->site_xmat+imu*9;
     y[6]=atan2(r[3],r[0]); y[7]=r[8];y[8]=r[7];y[9]=d->qpos[2];
     for(int j=0;j<2;j++) for(int k=0;k<2;k++)y[10+2*j+k]=d->geom_xpos[3*foot[j]+k]-start->geom_xpos[3*foot[j]+k];
     y[14]=d->qpos[10];y[15]=d->qpos[15];
     y[16]=d->ctrl[3];y[17]=d->ctrl[8];
     if(r[8]<0.55) break;
   }
 }
 mj_deleteData(d);
 }
}
