/*
 * GRAVITY FIELD SIMULATOR  —  C / raylib
 * ═══════════════════════════════════════════════════════════════
 * Matches the web demo 1:1 in look and feel.
 *
 * CONTROLS
 *   LMB drag          spawn body  (drag = velocity direction)
 *   LMB click body    lock / follow body
 *   LMB click empty   deselect
 *   RMB click         spawn context menu at cursor
 *   RMB drag          pan camera
 *   Scroll wheel      zoom toward cursor
 *   WASD / arrows     free-fly (pan world)
 *   Q / E             tilt camera
 *   Z / X             rotate camera
 *   F                 reset camera to default view
 *   1                 spawn Planet at cursor
 *   2                 spawn Star at cursor
 *   3                 spawn Black Hole at cursor
 *   4                 spawn Neutron Star at cursor
 *   N                 supernova body nearest cursor
 *   M                 supernova biggest body
 *   SPACE             pause / unpause
 *   T                 toggle trails
 *   G                 toggle grid detail
 *   B                 toggle bloom shader
 *   R                 reset demo
 *   DEL               clear all
 * ═══════════════════════════════════════════════════════════════
 */

#include "raylib.h"
#include "rlgl.h"
#include "raymath.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <time.h>

/* ─────────────────────── TUNABLES ─────────────────────── */
#define GRID_N          42          /* 50×50 = 2500 pts — fast & crisp      */
#define GRID_HALF       310.0f      /* world-units each side                 */
#define MAX_MESH_DEPTH  180.0f      /* max visual well depth                 */

#define MAX_BODIES      4000
#define BG_STARS        1000
#define MAX_WAVES       32
#define MAX_TRAIL       80

#define G_PHYS          60000.0f
#define G_VIS           1800.0f    /* visual grid deformation strength       */
#define SOFT_P          18.0f      /* physics softening                      */
#define SOFT_V          30.0f      /* visual softening                       */

/* Camera — same values as JS demo */
#define FOCAL           560.0f
#define CAM_D0          680.0f
#define CRX_DEF         0.70f      /* default tilt (radians, ~37°)           */
#define CRY_DEF         0.18f      /* default side rotation                  */
#define SCREEN_CY       0.40f      /* grid horizon at 45% from top           */

/* Barnes-Hut */
#define BH_MAX          400000
#define BH_THETA        0.85f

/* UI */
#define TB_W            135        /* toolbar width                          */
#define HUD_H           90         /* HUD height at top                      */

/* Fragmentation */
#define FRAG_SPEED      420.0f
#define FRAG_MINMASS    18.0f

/* ─────────────────────── POST-PROCESS SHADER ─────────────────────── */
static const char *FSHADER =
"#version 330\n"
"in vec2 fragTexCoord; out vec4 finalColor;\n"
"uniform sampler2D texture0;\n"
"uniform vec2 resolution; uniform int bhCount;\n"
"uniform vec2 bhPos[8]; uniform float bhMass[8];\n"
"void main(){\n"
"  vec2 uv=fragTexCoord; uv.y=1.0-uv.y;\n"
"  vec2 d=vec2(0);\n"
"  for(int i=0;i<bhCount&&i<8;i++){\n"
"    vec2 p=bhPos[i]/resolution; p.y=1.0-p.y;\n"
"    vec2 r=uv-p; float r2=dot(r,r)+0.0002;\n"
"    d-=normalize(r)*(bhMass[i]*0.000025)/(resolution.x*r2);\n"
"  }\n"
"  vec2 uv2=clamp(uv+d,0.001,0.999);\n"
"  vec4 base=texture(texture0,uv2);\n"
"  vec2 tx=1.0/resolution; vec4 bloom=vec4(0); float ws=0;\n"
"  for(int x=-3;x<=3;x++)for(int y=-3;y<=3;y++){\n"
"    float w=1.0/(1.0+float(x*x+y*y));\n"
"    vec4 s=texture(texture0,uv2+vec2(x,y)*tx*2.5);\n"
"    float lum=dot(s.rgb,vec3(0.299,0.587,0.114));\n"
"    bloom+=s*max(0.0,lum-0.33)*w; ws+=w;\n"
"  }\n"
"  bloom/=ws;\n"
"  finalColor=vec4(min(base.rgb+bloom.rgb*3.0,vec3(2.2)),base.a);\n"
"}\n";

/* ─────────────────────── TYPES ─────────────────────── */
typedef enum { T_PLANET=0,T_STAR,T_BLACKHOLE,T_NEUTRON,T_PARTICLE } BT;
typedef enum { S_PLANET=0,S_STAR,S_BLACKHOLE,S_NEUTRON } SM;

typedef struct {
    BT type; bool alive;
    Vector2 pos,vel,acc;
    float mass,radius;
    Color color;
    Vector2 trail[MAX_TRAIL]; int th,tlen;   /* trail ring-buffer */
    float life,maxLife;                       /* particle only     */
} Body;

typedef struct {
    float cx,cy,half,tm,comx,comy;
    int ch[4],bi;
} BHNode;

typedef struct { bool on; Vector2 pos; float r,life,str; } GravWave;

/* ─────────────────────── GLOBALS ─────────────────────── */
static int   SW=1920, SH=1080;

static Body  bodies[MAX_BODIES]; static int  nbody=0;
static BHNode bh[BH_MAX];        static int  nbh=0;
static GravWave waves[MAX_WAVES];

/* grid */
static float gx[GRID_N*GRID_N], gz[GRID_N*GRID_N];
static float gy[GRID_N*GRID_N];   /* deformation, negative = deep */
static float gsx[GRID_N*GRID_N], gsy[GRID_N*GRID_N];

/* bg stars */
static Vector2 bs[BG_STARS]; static float bsz[BG_STARS]; static unsigned char bsa[BG_STARS];

/* camera */
static float camX=0,camY=0,camZoom=1.0f;
static float crx=CRX_DEF,cry=CRY_DEF;
static float CRXC,CRXS,CRYC,CRYS;

/* shader */
static RenderTexture2D rtex; static Shader psh;
static bool shOK=false;
static int uRes,uBhCnt,uBhPos,uBhMass;

/* flags */
static bool paused=false,trails=true,gridFull=true,useBloom=true;
static float flashAmt=0, fpsSmooth=60;
static int selBody=-1;
static float simTime=0;

/* spawn */
static SM    spawnMode=S_PLANET;
static bool  spawning=false;
static Vector2 spWS,spWE,lmbP; static float lmbD=0;

/* context menu */
static bool    ctxOpen=false;
static Vector2 ctxSP={0},ctxWP={0};  /* screen pos, world pos */

/* BH scratch */
static Vector2 na[MAX_BODIES];
static int stk[4096];

/* ─────────────────────── MATH HELPERS ─────────────────────── */
static float clampf(float x,float a,float b){return x<a?a:x>b?b:x;}
static float randf(float a,float b){return a+((float)rand()/(float)RAND_MAX)*(b-a);}
static float vlen(Vector2 v){return sqrtf(v.x*v.x+v.y*v.y);}
static Vector2 rdir(void){float a=randf(0,6.2832f);return(Vector2){cosf(a),sinf(a)};}
static float m2r(float m){return 2.5f+powf(m,0.35f)*0.6f;}
static void  updTrig(void){CRXC=cosf(crx);CRXS=sinf(crx);CRYC=cosf(cry);CRYS=sinf(cry);}

/* ─────────────────────── CAMERA ─────────────────────── */
/*  World → Screen
    wx/wz = horizontal world plane (physics lives here)
    wy    = vertical (grid deformation only, +ve = above plane)  */
static Vector2 w2s(float wx,float wy,float wz){
    float tx=(wx-camX)*camZoom, tz=(wz-camY)*camZoom, ty=wy*camZoom;
    float rx  =  tx*CRYC + tz*CRYS;
    float rz0 = -tx*CRYS + tz*CRYC;
    float ry  =  ty*CRXC - rz0*CRXS;
    float rz  =  ty*CRXS + rz0*CRXC;
    float dep = rz + CAM_D0;
    if(dep < 8.0f) return (Vector2){-9999,-9999};
    float s = FOCAL/dep;
    return (Vector2){ SW*0.5f + rx*s,  SH*SCREEN_CY + ry*s };
}

/*  Screen → World (analytical inverse for wy=0 plane)
    Used for accurate spawn placement & pan  */
static Vector2 s2w(float sx,float sy){
    float dsy = sy - SH*SCREEN_CY;
    float den  = dsy*CRXC/FOCAL + CRXS;
    if(fabsf(den)<0.0001f) return (Vector2){0,0};
    float rz0  = -(dsy*CAM_D0/FOCAL)/den;
    float dep  = rz0*CRXC + CAM_D0;
    if(dep<8.0f) return (Vector2){0,0};
    float rx   = (sx - SW*0.5f)*dep/FOCAL;
    float tx   = rx*CRYC - rz0*CRYS;
    float tz   = rx*CRYS + rz0*CRYC;
    return (Vector2){ tx/camZoom+camX, tz/camZoom+camY };
}

/* ─────────────────────── GRID ─────────────────────── */
/* Sample grid deformation at world position (bilinear interpolation)
   This makes bodies sit inside their gravity well, not float above it */
static float sampleGridY(float wx, float wz){
    float nj=(wx+GRID_HALF)/(GRID_HALF*2.0f)*(GRID_N-1);
    float ni=(wz+GRID_HALF)/(GRID_HALF*2.0f)*(GRID_N-1);
    int i0=(int)ni, j0=(int)nj;
    if (i0 < 0) i0 = 0;
    if (i0 > GRID_N - 2) i0 = GRID_N - 2;

   if (j0 < 0) j0 = 0;
   if (j0 > GRID_N - 2) j0 = GRID_N - 2;
    float ti=ni-i0, tj=nj-j0;
    float y00=gy[i0*GRID_N+j0], y01=gy[i0*GRID_N+j0+1];
    float y10=gy[(i0+1)*GRID_N+j0], y11=gy[(i0+1)*GRID_N+j0+1];
    return y00*(1-ti)*(1-tj)+y01*(1-ti)*tj+y10*ti*(1-tj)+y11*ti*tj;
}

static void initGrid(void){
    for(int i=0;i<GRID_N;i++)
        for(int j=0;j<GRID_N;j++){
            int k=i*GRID_N+j;
            gx[k]=-GRID_HALF + j*(GRID_HALF*2.0f/(GRID_N-1));
            gz[k]=-GRID_HALF + i*(GRID_HALF*2.0f/(GRID_N-1));
        }
}

static void updateGrid(void){
    for(int k=0;k<GRID_N*GRID_N;k++){
        float px=gx[k], pz=gz[k], dy=0;
        /* body deformation */
        for(int b=0;b<nbody;b++){
            if(!bodies[b].alive||bodies[b].type==T_PARTICLE) continue;
            float dx=px-bodies[b].pos.x, dz=pz-bodies[b].pos.y;
            float d=sqrtf(dx*dx+dz*dz+SOFT_V*SOFT_V);
            dy -= G_VIS*bodies[b].mass/(d*d+900.0f);
        }
        /* wave deformation */
        for(int w=0;w<MAX_WAVES;w++){
            if(!waves[w].on) continue;
            float dx=px-waves[w].pos.x, dz=pz-waves[w].pos.y;
            float dist=fabsf(sqrtf(dx*dx+dz*dz)-waves[w].r);
            if(dist<32.0f)
                dy += (cosf(dist*0.2f)*expf(-dist*0.07f)*waves[w].life*waves[w].str)*9.0f;
        }
        gy[k] = clampf(dy,-MAX_MESH_DEPTH,22.0f);
    }
}

static void projectGrid(void){
    for(int k=0;k<GRID_N*GRID_N;k++){
        /* wy = -gy*0.5 : negative deformation → positive wy → sinks in perspective */
        Vector2 sp = w2s(gx[k], -gy[k]*0.5f, gz[k]);
        gsx[k]=sp.x; gsy[k]=sp.y;
    }
}

/* depth colour matching JS demo exactly: blue → purple → magenta */
static Color depthCol(float d){
    float t=clampf(fabsf(d)/MAX_MESH_DEPTH,0,1);
    unsigned char r,g,b;
    if(t<0.5f){float s=t*2; r=(unsigned char)(s*100); g=(unsigned char)(80-80*s); b=255;}
    else       {float s=(t-0.5f)*2; r=(unsigned char)(100+155*s); g=0; b=(unsigned char)(255-165*s);}
    return (Color){r,g,b,255};
}

/* ─────────────────────── BARNES-HUT ─────────────────────── */
static int bhAlloc(float cx,float cy,float h){
    if(nbh>=BH_MAX)return -1;
    int n=nbh++;
    bh[n].cx=cx;bh[n].cy=cy;bh[n].half=h;
    bh[n].tm=0;bh[n].comx=cx;bh[n].comy=cy;
    bh[n].ch[0]=bh[n].ch[1]=bh[n].ch[2]=bh[n].ch[3]=-1;
    bh[n].bi=-1;
    return n;
}
static void bhIns(int ni,int bi){
    if(ni<0)return;
    float bm=bodies[bi].mass,bpx=bodies[bi].pos.x,bpy=bodies[bi].pos.y;
    float nm=bh[ni].tm+bm;
    bh[ni].comx=(bh[ni].comx*bh[ni].tm+bpx*bm)/nm;
    bh[ni].comy=(bh[ni].comy*bh[ni].tm+bpy*bm)/nm;
    bh[ni].tm=nm;
    if(bh[ni].bi==-1&&bh[ni].ch[0]==-1&&bh[ni].ch[1]==-1&&bh[ni].ch[2]==-1&&bh[ni].ch[3]==-1){bh[ni].bi=bi;return;}
    if(bh[ni].bi>=0){
        int ex=bh[ni].bi; bh[ni].bi=-1;
        float h2=bh[ni].half*0.5f;
        int qe=(bodies[ex].pos.x>=bh[ni].cx?1:0)+(bodies[ex].pos.y>=bh[ni].cy?2:0);
        float cx2=bh[ni].cx+(qe&1?h2:-h2),cy2=bh[ni].cy+(qe&2?h2:-h2);
        if(bh[ni].ch[qe]==-1)bh[ni].ch[qe]=bhAlloc(cx2,cy2,h2);
        bhIns(bh[ni].ch[qe],ex);
    }
    float h2=bh[ni].half*0.5f;
    int q=(bpx>=bh[ni].cx?1:0)+(bpy>=bh[ni].cy?2:0);
    float cx2=bh[ni].cx+(q&1?h2:-h2),cy2=bh[ni].cy+(q&2?h2:-h2);
    if(bh[ni].ch[q]==-1)bh[ni].ch[q]=bhAlloc(cx2,cy2,h2);
    bhIns(bh[ni].ch[q],bi);
}
static void bhBuild(void){
    nbh=0;
    float x0=FLT_MAX,x1=-FLT_MAX,y0=FLT_MAX,y1=-FLT_MAX;
    int cnt=0;
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive||bodies[i].type==T_PARTICLE)continue;
        if (bodies[i].pos.x < x0) x0 = bodies[i].pos.x;
        if (bodies[i].pos.x > x1) x1 = bodies[i].pos.x;
        if (bodies[i].pos.y < y0) y0 = bodies[i].pos.y;
        if (bodies[i].pos.y > y1) y1 = bodies[i].pos.y;
        cnt++;
    }
    if(!cnt)return;
    float cx=(x0+x1)*0.5f,cy=(y0+y1)*0.5f,half=fmaxf(x1-x0,y1-y0)*0.5f+1;
    bhAlloc(cx,cy,half);
    for(int i=0;i<nbody;i++)if(bodies[i].alive&&bodies[i].type!=T_PARTICLE)bhIns(0,i);
}
static Vector2 bhQuery(float px,float py,int qi){
    float ax=0,ay=0; int sp=0; stk[sp++]=0;
    while(sp>0){
        int ni=stk[--sp];
        if(ni<0||bh[ni].tm==0)continue;
        if(bh[ni].bi==qi)continue;
        float dx=bh[ni].comx-px,dy=bh[ni].comy-py;
        float d2=dx*dx+dy*dy+SOFT_P*SOFT_P,d=sqrtf(d2);
        float sw=bh[ni].half*2;
        if(bh[ni].bi>=0||(sw/d)<BH_THETA){float am=G_PHYS*bh[ni].tm/d2;ax+=dx/d*am;ay+=dy/d*am;}
        else{for(int c=0;c<4;c++)if(bh[ni].ch[c]!=-1)stk[sp++]=bh[ni].ch[c];}
    }
    return (Vector2){ax,ay};
}

/* ─────────────────────── PHYSICS ─────────────────────── */
static void physStep(float dt){
    float hh=0.5f*dt*dt;
    /* Step 1: positions */
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive)continue;
        if(bodies[i].type==T_PARTICLE){
            bodies[i].pos.x+=bodies[i].vel.x*dt; bodies[i].pos.y+=bodies[i].vel.y*dt;
            bodies[i].life-=dt;
            bodies[i].color.a=(unsigned char)(255*clampf(bodies[i].life/bodies[i].maxLife,0,1));
            continue;
        }
        bodies[i].pos.x+=bodies[i].vel.x*dt+bodies[i].acc.x*hh;
        bodies[i].pos.y+=bodies[i].vel.y*dt+bodies[i].acc.y*hh;
    }
    /* Step 2: new accels */
    bhBuild();
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive||bodies[i].type==T_PARTICLE){na[i]=(Vector2){0,0};continue;}
        na[i]=bhQuery(bodies[i].pos.x,bodies[i].pos.y,i);
    }
    /* Step 3: velocities + trail + BH accretion */
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive||bodies[i].type==T_PARTICLE)continue;
        bodies[i].vel.x+=0.5f*(bodies[i].acc.x+na[i].x)*dt;
        bodies[i].vel.y+=0.5f*(bodies[i].acc.y+na[i].y)*dt;
        bodies[i].acc=na[i];
        /* trail */
        if(trails){bodies[i].trail[bodies[i].th]=bodies[i].pos;bodies[i].th=(bodies[i].th+1)%MAX_TRAIL;if(bodies[i].tlen<MAX_TRAIL)bodies[i].tlen++;}
        /* black hole accretion */
        if(bodies[i].type==T_BLACKHOLE){
            for(int j=0;j<nbody;j++){
                if(j==i||!bodies[j].alive||bodies[j].type==T_PARTICLE)continue;
                float dx=bodies[i].pos.x-bodies[j].pos.x,dy=bodies[i].pos.y-bodies[j].pos.y;
                float d2=dx*dx+dy*dy+10,d=sqrtf(d2);
                float pull=bodies[i].mass*1200.0f/d2;
                bodies[j].vel.x+=dx/d*pull*dt; bodies[j].vel.y+=dy/d*pull*dt;
                if(d<bodies[i].radius+bodies[j].radius+3){bodies[j].alive=false;if(j==selBody)selBody=-1;}
            }
        }
    }
    /* Shockwaves */
    for(int w=0;w<MAX_WAVES;w++){
        if(!waves[w].on)continue;
        waves[w].r+=280.0f*dt; waves[w].life-=dt*0.38f;
        if(waves[w].life<=0||waves[w].r>900){waves[w].on=false;continue;}
        for(int i=0;i<nbody;i++){
            if(!bodies[i].alive||bodies[i].type==T_PARTICLE)continue;
            float dx=bodies[i].pos.x-waves[w].pos.x,dy=bodies[i].pos.y-waves[w].pos.y;
            float dist=vlen((Vector2){dx,dy}),thick=14;
            if(dist>waves[w].r-thick&&dist<waves[w].r+thick){
                float imp=waves[w].str*clampf(1-waves[w].r/900,0,1)/(bodies[i].mass+5);
                bodies[i].vel.x+=dx/(dist+.001f)*imp; bodies[i].vel.y+=dy/(dist+.001f)*imp;
            }
        }
    }
    /* Collisions */
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive||bodies[i].type==T_PARTICLE||bodies[i].type==T_BLACKHOLE)continue;
        for(int j=i+1;j<nbody;j++){
            if(!bodies[j].alive||bodies[j].type==T_PARTICLE||bodies[j].type==T_BLACKHOLE)continue;
            float dx=bodies[j].pos.x-bodies[i].pos.x,dy=bodies[j].pos.y-bodies[i].pos.y;
            float r=bodies[i].radius+bodies[j].radius;
            if(dx*dx+dy*dy>=r*r)continue;
            float m=bodies[i].mass+bodies[j].mass;
            float cvx=(bodies[i].vel.x*bodies[i].mass+bodies[j].vel.x*bodies[j].mass)/m;
            float cvy=(bodies[i].vel.y*bodies[i].mass+bodies[j].vel.y*bodies[j].mass)/m;
            float cpx=(bodies[i].pos.x*bodies[i].mass+bodies[j].pos.x*bodies[j].mass)/m;
            float cpy=(bodies[i].pos.y*bodies[i].mass+bodies[j].pos.y*bodies[j].mass)/m;
            float rvx=bodies[i].vel.x-bodies[j].vel.x,rvy=bodies[i].vel.y-bodies[j].vel.y;
            float rv=sqrtf(rvx*rvx+rvy*rvy);
            /* shockwave on collision */
            for(int w=0;w<MAX_WAVES;w++)if(!waves[w].on){waves[w]=(GravWave){true,(Vector2){cpx,cpy},0,1,clampf(rv*.3f,.4f,2)};break;}
            flashAmt=0.4f;
            if(rv>=FRAG_SPEED&&bodies[i].mass>=FRAG_MINMASS&&bodies[j].mass>=FRAG_MINMASS){
                /* fragmentation */
                int nf=3+rand()%3;
                bodies[i].alive=false; bodies[j].alive=false;
                if(i==selBody||j==selBody)selBody=-1;
                for(int f=0;f<nf&&nbody<MAX_BODIES-1;f++){
                    Vector2 d=rdir(); float kick=randf(80,rv*.6f),sign=(f%2==0)?1:-1;
                    float fm=fmaxf(1.5f,m/(float)nf);
                    Body fr={0}; fr.alive=true; fr.type=fm>140?T_STAR:T_PLANET;
                    fr.mass=fm; fr.radius=m2r(fm);
                    fr.pos=(Vector2){cpx,cpy}; fr.vel=(Vector2){cvx+d.x*kick*sign,cvy+d.y*kick*sign};
                    fr.color=(Color){
                        (unsigned char)clampf((bodies[i].color.r+bodies[j].color.r)/2.f+randf(-25,25),50,255),
                        (unsigned char)clampf((bodies[i].color.g+bodies[j].color.g)/2.f+randf(-25,25),50,255),
                        (unsigned char)clampf((bodies[i].color.b+bodies[j].color.b)/2.f+randf(-25,25),50,255),255};
                    bodies[nbody++]=fr;
                }
            } else {
                /* merge */
                bodies[i].mass=m; bodies[i].pos=(Vector2){cpx,cpy}; bodies[i].vel=(Vector2){cvx,cvy};
                bodies[i].radius=m2r(m); bodies[i].type=m>160?T_STAR:T_PLANET;
                bodies[i].color=(Color){(bodies[i].color.r+bodies[j].color.r)/2,(bodies[i].color.g+bodies[j].color.g)/2,(bodies[i].color.b+bodies[j].color.b)/2,255};
                bodies[i].acc=(Vector2){0,0}; bodies[j].alive=false;
                if(j==selBody)selBody=-1;
            }
        }
    }
    /* compact dead */
    int alive=0;
    for(int i=0;i<nbody;i++){
        if(!bodies[i].alive||(bodies[i].type==T_PARTICLE&&bodies[i].life<=0))continue;
        if(alive!=i)bodies[alive]=bodies[i];
        alive++;
    }
    if(selBody>=alive)selBody=-1;
    nbody=alive;
}

/* ─────────────────────── SPAWN HELPERS ─────────────────────── */
static const char *snames[]={"PLANET","STAR","SINGULARITY","NEUTRON"};
static const Color scols[]={{80,170,255,255},{255,210,60,255},{255,30,130,255},{180,240,255,255}};

static void addWave(Vector2 p,float str){for(int w=0;w<MAX_WAVES;w++)if(!waves[w].on){waves[w]=(GravWave){true,p,0,1,clampf(str,0.3f,2.5f)};return;}}

static void spawnBody(SM mode,Vector2 pos,Vector2 vel){
    if(nbody>=MAX_BODIES)return;
    Body b={0}; b.alive=true; b.pos=pos; b.vel=vel;
    switch(mode){
        case S_PLANET:   b.type=T_PLANET;    b.mass=randf(20,140);   b.radius=m2r(b.mass); b.color=(Color){(unsigned char)(60+rand()%140),(unsigned char)(100+rand()%155),(unsigned char)(180+rand()%75),255}; break;
        case S_STAR:     b.type=T_STAR;      b.mass=randf(160,1000); b.radius=m2r(b.mass); b.color=(Color){(unsigned char)(220+rand()%35),(unsigned char)(180+rand()%75),(unsigned char)(40+rand()%80),255};  break;
        case S_BLACKHOLE:b.type=T_BLACKHOLE; b.mass=randf(800,10000);b.radius=12+b.mass*.003f; b.color=(Color){20,20,25,255}; break;
        case S_NEUTRON:  b.type=T_NEUTRON;   b.mass=randf(300,600);  b.radius=8; b.color=(Color){200,220,255,255}; break;
    }
    bodies[nbody++]=b;
}

static void addParticles(Vector2 p,int n,float spd,Color c){
    for(int i=0;i<n&&nbody<MAX_BODIES-1;i++){
        Vector2 d=rdir(); float sp2=randf(spd*.5f,spd*1.5f),ml=randf(.5f,2.5f);
        Body pt={0}; pt.alive=true; pt.type=T_PARTICLE; pt.pos=p;
        pt.vel=(Vector2){d.x*sp2,d.y*sp2}; pt.mass=.05f; pt.radius=randf(1,3);
        pt.life=ml; pt.maxLife=ml;
        pt.color=(Color){(unsigned char)clampf(c.r+randf(-40,40),50,255),(unsigned char)clampf(c.g+randf(-40,40),0,255),(unsigned char)clampf(c.b+randf(-40,40),0,255),255};
        bodies[nbody++]=pt;
    }
}

static void supernova(int idx){
    if(idx<0||idx>=nbody||!bodies[idx].alive||bodies[idx].type==T_PARTICLE)return;
    float mass=bodies[idx].mass; Vector2 pos=bodies[idx].pos,vel=bodies[idx].vel;
    bodies[idx].alive=false; if(idx==selBody)selBody=-1;
    flashAmt=1.0f; addWave(pos,clampf((1500+mass*.7f)*.001f,.5f,3));
    addParticles(pos,(int)clampf(mass*2.5f,150,800),randf(250,850),(Color){220,120,40,255});
    Body rem={0}; rem.alive=true; rem.pos=pos; rem.vel=vel;
    if(mass>3200){rem.type=T_BLACKHOLE;rem.mass=mass*.7f;rem.radius=12+rem.mass*.003f;rem.color=(Color){20,20,25,255};addParticles(pos,50,200,(Color){100,80,220,255});}
    else         {rem.type=T_NEUTRON;rem.mass=mass*.35f;rem.radius=8;rem.color=(Color){200,230,255,255};}
    bodies[nbody++]=rem;
}
static void superBiggest(void){int b=-1;float bm=0;for(int i=0;i<nbody;i++)if(bodies[i].alive&&bodies[i].type!=T_PARTICLE&&bodies[i].mass>bm){bm=bodies[i].mass;b=i;}if(b>=0)supernova(b);}
static void superNearest(Vector2 cursor){
    Vector2 wc=s2w(cursor.x,cursor.y);int b=-1;float bd=FLT_MAX;
    for(int i=0;i<nbody;i++){if(!bodies[i].alive||bodies[i].type==T_PARTICLE)continue;float dx=bodies[i].pos.x-wc.x,dy=bodies[i].pos.y-wc.y,d=dx*dx+dy*dy;if(d<bd){bd=d;b=i;}}
    if(b>=0)supernova(b);
}

static void reset(void){
    nbody=0; selBody=-1; camX=0; camY=0; camZoom=1.0f;
    crx=CRX_DEF; cry=CRY_DEF; updTrig();
    for(int w=0;w<MAX_WAVES;w++)waves[w].on=false;
    /* Big central star creates the dramatic gravity well visible immediately */
    spawnBody(S_STAR,(Vector2){0,0},(Vector2){0,0});
    bodies[nbody-1].mass=9000; bodies[nbody-1].radius=m2r(9000); /* force large mass */
    bodies[nbody-1].color=(Color){255,230,120,255};
    spawnBody(S_PLANET,(Vector2){180,0},(Vector2){0,115});
    spawnBody(S_PLANET,(Vector2){-260,0},(Vector2){0,-90});
    spawnBody(S_PLANET,(Vector2){0,220},(Vector2){-80,0});
}

static void initStars(void){
    for(int i=0;i<BG_STARS;i++){bs[i]=(Vector2){randf(-10000,10000),randf(-10000,10000)};bsz[i]=randf(1,3);bsa[i]=(unsigned char)(30+rand()%200);}
}

/* ─────────────────────── RENDER ─────────────────────── */

/* Grid — one batched rlgl draw call */
static void drawGrid(void){
    int step = gridFull ? 1 : 2;

    rlBegin(RL_LINES);

    for(int i=0;i<GRID_N-step;i+=step){
        for(int j=0;j<GRID_N-step;j+=step){

            int k  = i*GRID_N + j;
            int kr = i*GRID_N + (j+step);
            int kd = (i+step)*GRID_N + j;

            if(gsx[k] < -9000 || gsx[kr] < -9000 || gsx[kd] < -9000) continue;

            // horizontal line
            float av1 = (gy[k] + gy[kr]) * 0.5f;
            float t1 = clampf(fabsf(av1) / MAX_MESH_DEPTH, 0, 1);
            Color c1 = depthCol(av1);

            c1.a = (unsigned char)(clampf(0.15f + t1*0.95f, 0, 1) * 255);

            rlColor4ub(c1.r, c1.g, c1.b, c1.a);
            rlVertex2f(gsx[k],  gsy[k]);
            rlVertex2f(gsx[kr], gsy[kr]);

            // vertical line
            float av2 = (gy[k] + gy[kd]) * 0.5f;
            float t2 = clampf(fabsf(av2) / MAX_MESH_DEPTH, 0, 1);
            Color c2 = depthCol(av2);

            c2.a = (unsigned char)(clampf(0.15f + t2*0.95f, 0, 1) * 255);

            rlColor4ub(c2.r, c2.g, c2.b, c2.a);
            rlVertex2f(gsx[k],  gsy[k]);
            rlVertex2f(gsx[kd], gsy[kd]);
        }
    }

    rlEnd();
}

/* Bodies — glow matches JS demo */
static void drawBodies(void){
    for(int i=0;i<nbody;i++){
        Body *b=&bodies[i]; if(!b->alive)continue;
        Vector2 sp=w2s(b->pos.x,0,b->pos.y);
        if(sp.x<-200||sp.x>SW+200||sp.y<-200||sp.y>SH+200)continue;

        if(b->type==T_PARTICLE){
            DrawCircleV(sp,fmaxf(.8f,b->radius),b->color); continue;
        }
        /* recalculate screen position with body ON the grid surface */
        float bodyGY=sampleGridY(b->pos.x,b->pos.y);
        sp=w2s(b->pos.x,-bodyGY*0.5f,b->pos.y);
        if(sp.x<-200||sp.x>SW+200||sp.y<-200||sp.y>SH+200)continue;
        float sc=FOCAL/CAM_D0*camZoom;
        float sr=fmaxf(3.0f,b->radius*sc*2.5f);

        if(b->type==T_BLACKHOLE){
            for(int g=6;g>=1;g--)DrawCircleV(sp,sr+g*14.f,(Color){120,50,255,(unsigned char)(10*g)});
            DrawCircle((int)sp.x,(int)sp.y,(int)sr*0.75f,BLACK);
            DrawRing(sp,sr*.9f,sr*1.8f,0,360,80,(Color){100,50,200,50});
            DrawRing(sp,sr*.9f,sr*1.15f,0,360,80,(Color){180,80,255,140});
        } else {
            /* matches JS: 7 glow rings with alpha (8+g*8)/255 */
            for(int g=7;g>=1;g--)
                DrawCircleV(sp,sr+g*7.0f,(Color){b->color.r,b->color.g,b->color.b,(unsigned char)(8+g*8)});
            unsigned char cr=(unsigned char)clampf(b->color.r+80,0,255);
            unsigned char cg=(unsigned char)clampf(b->color.g+80,0,255);
            unsigned char cb=(unsigned char)clampf(b->color.b+80,0,255);
            DrawCircleGradient((int)sp.x,(int)sp.y,(int)sr,(Color){cr,cg,cb,255},b->color);
            /* neutron star pulse */
            if(b->type==T_NEUTRON){
                float pf=(sinf(simTime*4.f)+1.f)*.5f;
                DrawRing(sp,sr+2,sr+10+pf*10,0,360,36,(Color){200,220,255,(unsigned char)(80*pf)});
            }
        }
        /* follow ring */
        if(i==selBody){
            DrawCircleLinesV(sp,sr+10,(Color){255,184,77,200});
            DrawCircleLinesV(sp,sr+13,(Color){255,184,77,70});
        }
        /* trail */
        if(trails&&b->tlen>1){
            int head=b->th;
            for(int t=1;t<b->tlen;t++){
                int i0=(head-t+MAX_TRAIL)%MAX_TRAIL,i1=(head-t-1+MAX_TRAIL)%MAX_TRAIL;
                Vector2 p0=w2s(b->trail[i0].x,0,b->trail[i0].y);
                Vector2 p1=w2s(b->trail[i1].x,0,b->trail[i1].y);
                if(p0.x<-9000||p1.x<-9000)continue;
                DrawLineV(p0,p1,(Color){b->color.r,b->color.g,b->color.b,(unsigned char)(180*(float)t/b->tlen)});
            }
        }
    }
}

/* Shockwave rings */
static void drawWaves(void){
    for(int w=0;w<MAX_WAVES;w++){
        if(!waves[w].on)continue;
        Vector2 sp=w2s(waves[w].pos.x,0,waves[w].pos.y);
        if(sp.x<-9000)continue;
        float rScr=waves[w].r*(FOCAL/CAM_D0)*camZoom;
        unsigned char a=(unsigned char)(220*waves[w].life);
        DrawRing(sp,rScr-7,rScr+7,0,360,80,(Color){255,200,120,a});
    }
}

/* Spawn velocity arrow */
static void drawArrow(void){
    if(!spawning||lmbD<8)return;
    Vector2 p0=w2s(spWS.x,0,spWS.y),p1=w2s(spWE.x,0,spWE.y);
    if(p0.x<-9000||p1.x<-9000)return;
    DrawLineEx(p0,p1,2,(Color){255,80,100,200});
    DrawCircleV(p0,5,(Color){255,255,255,220});
    Vector2 dir=Vector2Normalize(Vector2Subtract(p1,p0));
    Vector2 perp={-dir.y,dir.x};
    DrawTriangle(Vector2Add(p1,Vector2Scale(dir,-14)),Vector2Add(p1,Vector2Scale(perp,7)),Vector2Add(p1,Vector2Scale(perp,-7)),(Color){255,80,100,200});
}

/* Right-click context menu */
static void drawCtxMenu(void){
    if(!ctxOpen)return;
    int mx=(int)ctxSP.x,my=(int)ctxSP.y;
    if(mx+165>SW)mx=SW-170;
    if(my+175>SH)my=SH-180;
    DrawRectangle(mx,my,160,170,(Color){5,10,22,250});
    DrawRectangleLines(mx,my,160,170,(Color){0,180,220,170});
    DrawText("SPAWN",mx+8,my+6,11,(Color){0,180,220,200});
    static const char *opts[]={"[ 1 ]  Planet","[ 2 ]  Star","[ 3 ]  Singularity","[ 4 ]  Neutron Star"};
    for(int i=0;i<4;i++){
        Rectangle r={(float)(mx+4),(float)(my+24+i*35),152.f,31.f};
        bool hov=CheckCollisionPointRec(GetMousePosition(),r);
        DrawRectangleRec(r,hov?(Color){20,45,100,255}:(Color){10,20,45,200});
        DrawCircle(mx+16,my+39+i*35,7,scols[i]);
        if(i==2)DrawCircle(mx+16,my+39+i*35,3,BLACK);
        DrawText(opts[i],mx+28,my+31+i*35,13,hov?WHITE:(Color){160,170,195,255});
        if(hov&&IsMouseButtonPressed(MOUSE_LEFT_BUTTON)){
            spawnMode=(SM)i; spawnBody(spawnMode,ctxWP,(Vector2){0,0});
            addWave(ctxWP,0.5f); ctxOpen=false;
        }
    }
    /* close on outside click */
    if(IsMouseButtonPressed(MOUSE_LEFT_BUTTON)){
        Rectangle mr={(float)mx,(float)my,160.f,170.f};
        if(!CheckCollisionPointRec(GetMousePosition(),mr))ctxOpen=false;
    }
    if(IsMouseButtonPressed(MOUSE_RIGHT_BUTTON))ctxOpen=false;
}

/* HUD overlay */
static void drawHUD(int np,int nw){
    DrawRectangle(0,0,SW-TB_W,HUD_H,(Color){0,0,0,130});
    DrawLine(0,HUD_H,SW-TB_W,HUD_H,(Color){0,150,200,50});
    DrawText("GRAVITY FIELD SIMULATOR",14,8,22,(Color){0,212,255,255});
    DrawText("LMB drag:spawn  ·  RMB click:spawn menu  ·  RMB drag:pan  ·  Scroll:zoom  ·  WASD:fly  ·  F:reset view",14,36,13,(Color){70,110,140,255});
    DrawText("1-4:spawn at cursor  ·  N:supernova  ·  M:biggest  ·  SPACE:pause  ·  T:trails  ·  G:grid  ·  B:bloom  ·  R:reset  ·  DEL:clear",14,54,13,(Color){70,110,140,255});
    char buf[256];
    snprintf(buf,sizeof(buf),"Bodies:%d  Physics:%d  BH-nodes:%d  Waves:%d  Zoom:%.2fx  Bloom:%s  Trails:%s",
        nbody,np,nbh,nw,(double)camZoom,(shOK&&useBloom)?"ON":"OFF",trails?"ON":"OFF");
    DrawText(buf,14,74,12,(Color){90,130,155,255});

    /* FPS top-right */
    char fps[24]; snprintf(fps,sizeof(fps),"%.0f FPS",fpsSmooth);
    Color fc=fpsSmooth>=55?(Color){58,255,160,255}:fpsSmooth>=30?(Color){255,184,77,255}:(Color){255,60,60,255};
    int fw=MeasureText(fps,22);
    DrawRectangle(SW-TB_W-fw-24,5,fw+18,32,(Color){0,0,0,140});
    DrawText(fps,SW-TB_W-fw-14,10,22,fc);

    /* Paused banner */
    if(paused){int pw=MeasureText("PAUSED",28);DrawRectangle(SW/2-pw/2-14,5,pw+28,38,(Color){0,0,0,160});DrawText("PAUSED",SW/2-pw/2,9,28,RED);}

    /* Selected body panel */
    if(selBody>=0&&selBody<nbody&&bodies[selBody].alive&&bodies[selBody].type!=T_PARTICLE){
        Body *b=&bodies[selBody];
        float spd=vlen(b->vel),dist=vlen(b->pos);
        const char *tn[]={"PLANET","STAR","BLACK HOLE","NEUTRON","PARTICLE"};
        int px=14,py=SH-128;
        DrawRectangleRounded((Rectangle){(float)px-4,(float)py-4,284,120},0.1f,8,(Color){0,0,0,155});
        DrawRectangleRoundedLines((Rectangle){(float)px-4,(float)py-4,284,120},0.1f,8,(Color){255,184,77,150});
        DrawText("[ LOCKED ON ]",px,py,13,(Color){255,184,77,255});
        DrawText(tn[b->type],px,py+17,20,WHITE);
        char ib[64];
        snprintf(ib,sizeof(ib),"Mass   : %.1f",(double)b->mass);   DrawText(ib,px,py+42,13,(Color){150,205,255,255});
        snprintf(ib,sizeof(ib),"Speed  : %.1f px/s",(double)spd);  DrawText(ib,px,py+59,13,(Color){150,205,255,255});
        snprintf(ib,sizeof(ib),"Radius : %.1f",(double)b->radius); DrawText(ib,px,py+76,13,(Color){150,205,255,255});
        snprintf(ib,sizeof(ib),"Dist   : %.0f",(double)dist);      DrawText(ib,px,py+93,13,(Color){120,130,150,255});
    } else if(selBody<0){
        DrawText("Click body: follow  ·  F: reset view  ·  SPACE: pause",14,SH-18,13,(Color){55,75,95,180});
    }

}

/* Spawn toolbar */
static void drawToolbar(void){
    int tx=SW-TB_W;
    DrawRectangle(tx,0,TB_W,SH,(Color){5,9,18,225});
    DrawRectangle(tx,0,1,SH,(Color){0,150,200,55});
    for(int i=0;i<4;i++){
        int by=i*74; bool sel=(i==(int)spawnMode);
        DrawRectangle(tx+1,by,TB_W-1,73,sel?(Color){18,28,55,255}:(Color){8,14,28,200});
        if(sel)DrawRectangle(tx+1,by,4,73,scols[i]);
        DrawLine(tx,by+73,SW,by+73,(Color){25,38,58,180});
        int ix=tx+TB_W/2,iy=by+24;
        if(i==2){DrawCircle(ix,iy,13,(Color){60,20,80,160});DrawCircleLinesV((Vector2){(float)ix,(float)iy},13,(Color){160,80,255,210});DrawCircle(ix,iy,5,BLACK);}
        else    {Color ic=sel?scols[i]:(Color){scols[i].r/2,scols[i].g/2,scols[i].b/2,180};DrawCircle(ix,iy,13,ic);}
        int lw=MeasureText(snames[i],10);
        DrawText(snames[i],tx+(TB_W-lw)/2,by+41,10,sel?WHITE:(Color){110,125,145,255});
        char hint[5]; snprintf(hint,sizeof(hint),"[%d]",i+1);
        int hw=MeasureText(hint,10);
        DrawText(hint,tx+(TB_W-hw)/2,by+55,10,(Color){65,78,98,200});
    }
}

/* ─────────────────────── MAIN ─────────────────────── */
int main(void){
    srand((unsigned int)time(NULL));

    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_WINDOW_MAXIMIZED);
    InitWindow(1920, 1080, "Gravity Field Simulator ");
    SetTargetFPS(60);

    /* get real screen size after OS applies maximize */
    SW = GetScreenWidth();
    SH = GetScreenHeight();
    if(SW<800){SW=1920;} if(SH<400){SH=1080;}

    /* render target for post-process */
    rtex = LoadRenderTexture(SW,SH);
    psh  = LoadShaderFromMemory(NULL,FSHADER);
    if(psh.id>0){
        shOK=true;
        uRes    = GetShaderLocation(psh,"resolution");
        uBhCnt  = GetShaderLocation(psh,"bhCount");
        uBhPos  = GetShaderLocation(psh,"bhPos");
        uBhMass = GetShaderLocation(psh,"bhMass");
        float res[2]={(float)SW,(float)SH};
        SetShaderValue(psh,uRes,res,SHADER_UNIFORM_VEC2);
    } else { shOK=false; useBloom=false; }

    updTrig();
    initGrid();
    initStars();
    reset();
    updateGrid();

    bool rmbHeld=false; Vector2 rmbLast={0}; float rmbDrag2=0;

    while(!WindowShouldClose()){
        float dt=GetFrameTime(); if(dt>.05f)dt=.05f;
        simTime+=dt;
        fpsSmooth+=(1.f/(dt>.0001f?dt:.016f)-fpsSmooth)*(dt/.5f);
        flashAmt=clampf(flashAmt-dt*1.6f,0,1);

        /* window resize */
        if(IsWindowResized()){
            SW=GetScreenWidth(); SH=GetScreenHeight();
            UnloadRenderTexture(rtex); rtex=LoadRenderTexture(SW,SH);
            if(shOK){float res[2]={(float)SW,(float)SH};SetShaderValue(psh,uRes,res,SHADER_UNIFORM_VEC2);}
        }

        Vector2 mp=GetMousePosition();
        bool onTB=(mp.x>=SW-TB_W);

        /* ── keyboard ── */
        if(IsKeyPressed(KEY_SPACE)) paused=!paused;
        if(IsKeyPressed(KEY_T))     trails=!trails;
        if(IsKeyPressed(KEY_G))     gridFull=!gridFull;
        if(IsKeyPressed(KEY_B))     useBloom=!useBloom;
        if(IsKeyPressed(KEY_R))     { reset(); updateGrid(); }
        if(IsKeyPressed(KEY_N))     superNearest(mp);
        if(IsKeyPressed(KEY_M))     superBiggest();
        if(IsKeyPressed(KEY_DELETE))  { nbody=0; selBody=-1; }
        if(IsKeyPressed(KEY_F))     { camX=0; camY=0; camZoom=1.0f; selBody=-1; }
        /* camera angle is fixed — matches web demo exactly */
        /* number keys: change type AND spawn at cursor */
        #define NKEY(key,mode) if(IsKeyPressed(key)){spawnMode=mode;if(!onTB){Vector2 wp=s2w(mp.x,mp.y);spawnBody(mode,wp,(Vector2){0,0});addWave(wp,.4f);}}
        NKEY(KEY_ONE,   S_PLANET)
        NKEY(KEY_TWO,   S_STAR)
        NKEY(KEY_THREE, S_BLACKHOLE)
        NKEY(KEY_FOUR,  S_NEUTRON)
        #undef NKEY
        /* free-fly WASD */
        if(selBody<0){
            float spd=350.f/camZoom*dt;
            if(IsKeyDown(KEY_W)||IsKeyDown(KEY_UP))    camY-=spd;
            if(IsKeyDown(KEY_S)||IsKeyDown(KEY_DOWN))  camY+=spd;
            if(IsKeyDown(KEY_A)||IsKeyDown(KEY_LEFT))  camX-=spd;
            if(IsKeyDown(KEY_D)||IsKeyDown(KEY_RIGHT)) camX+=spd;
        }

        /* scroll zoom toward cursor */
        float wheel=GetMouseWheelMove();
        if(wheel!=0){
            Vector2 mw=s2w(mp.x,mp.y);
            float zd=wheel*.12f*camZoom;
            camZoom=clampf(camZoom+zd,.04f,14.f);
            Vector2 mw2=s2w(mp.x,mp.y);
            camX+=(mw.x-mw2.x); camY+=(mw.y-mw2.y);
        }

        /* RMB: drag = pan, click = context menu */
        if(IsMouseButtonPressed(MOUSE_RIGHT_BUTTON)){rmbLast=mp;rmbHeld=true;rmbDrag2=0;if(ctxOpen)ctxOpen=false;}
        if(IsMouseButtonDown(MOUSE_RIGHT_BUTTON)&&rmbHeld){
            Vector2 prev2=s2w(rmbLast.x,rmbLast.y),curr2=s2w(mp.x,mp.y);
            camX-=(curr2.x-prev2.x); camY-=(curr2.y-prev2.y);
            rmbDrag2+=vlen(Vector2Subtract(mp,rmbLast));
            rmbLast=mp; selBody=-1;
        }
        if(IsMouseButtonReleased(MOUSE_RIGHT_BUTTON)){
            if(rmbDrag2<8&&!onTB){ctxSP=mp;ctxWP=s2w(mp.x,mp.y);ctxOpen=true;}
            rmbHeld=false;
        }

        /* LMB: drag = spawn, click = select */
        if(IsMouseButtonPressed(MOUSE_LEFT_BUTTON)&&!onTB&&!ctxOpen){
            lmbP=mp; spWS=s2w(mp.x,mp.y); spWE=spWS; lmbD=0; spawning=true;
        }
        if(spawning&&IsMouseButtonDown(MOUSE_LEFT_BUTTON)){
            spWE=s2w(mp.x,mp.y); lmbD=Vector2Distance(mp,lmbP);
        }
        if(IsMouseButtonReleased(MOUSE_LEFT_BUTTON)&&spawning){
            spawning=false;
            if(lmbD<8){
                /* click: try to select body */
                Vector2 wc=s2w(lmbP.x,lmbP.y);
                int pick=-1; float bd=FLT_MAX;
                for(int i=0;i<nbody;i++){
                    if(!bodies[i].alive||bodies[i].type==T_PARTICLE)continue;
                    float dx=bodies[i].pos.x-wc.x,dy=bodies[i].pos.y-wc.y,d=dx*dx+dy*dy;
                    float hr=(bodies[i].radius+14.f/camZoom);
                    if(d<hr*hr&&d<bd){bd=d;pick=i;}
                }
                selBody=(pick>=0)?pick:-1;
            } else {
                /* drag: spawn with velocity */
                Vector2 vel={(spWS.x-spWE.x)*2.2f,(spWS.y-spWE.y)*2.2f};
                spawnBody(spawnMode,spWS,vel); addWave(spWS,.4f);
            }
        }
        /* LMB click on toolbar selects spawn type */
        if(IsMouseButtonPressed(MOUSE_LEFT_BUTTON)&&onTB){
            int slot=(int)mp.y/74; if(slot>=0&&slot<4)spawnMode=(SM)slot;
        }

        /* follow selected body */
        if(selBody>=0){
            if(selBody>=nbody||!bodies[selBody].alive||bodies[selBody].type==T_PARTICLE)selBody=-1;
            else{camX+=(bodies[selBody].pos.x-camX)*(1.f-.08f);camY+=(bodies[selBody].pos.y-camY)*(1.f-.08f);}
        }

        /* ── physics (2 substeps) ── */
        if(!paused){
            float step=dt*.5f;
            physStep(step); physStep(step);
            updateGrid();
        }
        projectGrid();

        /* shader BH uniforms */
        int bhc=0; float bhpa[16]={0},bhma[8]={0};
        if(shOK&&useBloom){
            for(int i=0;i<nbody&&bhc<8;i++){
                if(!bodies[i].alive||bodies[i].type!=T_BLACKHOLE)continue;
                Vector2 sp2=w2s(bodies[i].pos.x,0,bodies[i].pos.y);
                bhpa[bhc*2]=sp2.x; bhpa[bhc*2+1]=sp2.y;
                bhma[bhc]=bodies[i].mass; bhc++;
            }
            SetShaderValue(psh,uBhCnt,&bhc,SHADER_UNIFORM_INT);
            int c2=bhc>0?bhc:1;
            SetShaderValueV(psh,uBhPos,bhpa,SHADER_UNIFORM_VEC2,c2);
            SetShaderValueV(psh,uBhMass,bhma,SHADER_UNIFORM_FLOAT,c2);
        }

        /* ── RENDER ── */
        int np=0,nw=0;
        for(int i=0;i<nbody;i++)if(bodies[i].alive&&bodies[i].type!=T_PARTICLE)np++;
        for(int w=0;w<MAX_WAVES;w++)if(waves[w].on)nw++;

        if(shOK&&useBloom)BeginTextureMode(rtex); else BeginDrawing();

        ClearBackground((Color){2,4,8,255});

        /* ambient glow at grid centre */
        DrawCircleGradient(SW/2,(int)(SH*SCREEN_CY),(int)(360*camZoom+40),
            (Color){0,25,70,20},(Color){0,0,0,0});

        /* background stars */
        for(int i=0;i<BG_STARS;i++){
            Vector2 sp2=w2s(bs[i].x,0,bs[i].y);
            if(sp2.x<-10||sp2.x>SW+10||sp2.y<-10||sp2.y>SH+10)continue;
            DrawCircleV(sp2,bsz[i],(Color){255,255,255,bsa[i]});
        }

        drawGrid();
        drawWaves();
        drawBodies();
        drawArrow();

        if(flashAmt>0)DrawRectangle(0,0,SW,SH,(Color){200,140,255,(unsigned char)(155*flashAmt)});

        if(shOK&&useBloom){
            EndTextureMode();
            BeginDrawing();
            ClearBackground(BLACK);
            BeginShaderMode(psh);
            DrawTextureRec(rtex.texture,(Rectangle){0,0,(float)SW,-(float)SH},(Vector2){0,0},WHITE);
            EndShaderMode();
        }

        drawHUD(np,nw);
        drawToolbar();
        drawCtxMenu();   /* drawn last so it's on top of everything */

        EndDrawing();
    }

    if(shOK){UnloadRenderTexture(rtex);UnloadShader(psh);}
    CloseWindow();
    return 0;
}
