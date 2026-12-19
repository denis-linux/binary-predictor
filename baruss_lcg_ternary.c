/* Baruss-inspired family comparison, not a reconstruction of WordPerfect.
   cc -O3 -fopenmp baruss_lcg_ternary.c -o baruss_lcg_ternary
   ./baruss_lcg_ternary nba_results_01.txt 100000 > baruss_lcg_report.json
   Without OpenMP omit -fopenmp. Seed search sees the first quarter only. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>

typedef struct { uint64_t seed; unsigned hits, n; } Result;
static const char *names[] = {"binary", "ternary_skip_event", "ternary_drop_zero"};
static const char *families[] = {"park_miller_16807", "lcg32_1664525"};
static uint64_t step(int family, uint64_t x) {
    if (family == 0) return (16807ULL*x)%2147483647ULL;
    return (1664525ULL*x+1013904223ULL)&0xffffffffULL;
}
static int better(Result a, Result b) {
    if(!a.n) return 0;
    if(!b.n) return 1;
    uint64_t lhs=(uint64_t)a.hits*b.n, rhs=(uint64_t)b.hits*a.n;
    return lhs>rhs || (lhs==rhs && a.seed<b.seed);
}
static void score(int family, uint64_t seed, const unsigned char *bits, unsigned n, unsigned from, Result out[3], unsigned same[3], int majority) {
    uint64_t state=seed, range=family==0?2147483646ULL:4294967296ULL;
    unsigned raw=0, compressed=0;
    for(int k=0;k<3;k++) {out[k]=(Result){seed,0,0}; same[k]=0;}
    while(raw<n || compressed<n){
        state=step(family,state);
        uint64_t u=state-(family==0?1:0);
        unsigned binary=(unsigned)((u*2)/range), trit=(unsigned)((u*3)/range);
        if(raw<n) {
            if(raw>=from){
                out[0].n++;out[0].hits+=binary==bits[raw];same[0]+=bits[raw]==majority;
                if(trit!=1){out[1].n++;out[1].hits+=(trit==2)==bits[raw];same[1]+=bits[raw]==majority;}
            }
            raw++;
        }
        if(trit!=1 && compressed<n){
            if(compressed>=from){out[2].n++;out[2].hits+=(trit==2)==bits[compressed];same[2]+=bits[compressed]==majority;}
            compressed++;
        }
    }
}
static void print_result(Result r, unsigned n_events, unsigned same){
    printf("{\"predictions\":%u,\"correct\":%u,\"accuracy_pct\":%.9f,\"coverage_pct\":%.9f,\"majority_same_events_pct\":%.9f}", r.n,r.hits,100.0*r.hits/r.n,100.0*r.n/n_events,100.0*same/r.n);
}
int main(int argc, char **argv){
    const char *path=argc>1?argv[1]:"nba_results_01.txt";
    uint64_t budget=argc>2?strtoull(argv[2],NULL,10):100000;
    if(budget<1 || budget>2147483646ULL){fprintf(stderr,"invalid seed budget\n");return 2;}
    FILE *f=fopen(path,"rb"); if(!f){perror(path);return 2;}
    size_t cap=65536,n=0;unsigned char *bits=malloc(cap);int c;
    if(!bits)return 2;
    while((c=fgetc(f))!=EOF){if(c=='0'||c=='1'){if(n==cap){cap*=2;unsigned char *nb=realloc(bits,cap);if(!nb)return 2;bits=nb;}bits[n++]=(unsigned char)(c-'0');}else if(c!=' '&&c!='\n'&&c!='\r'&&c!='\t'){fprintf(stderr,"invalid bit\n");return 2;}}
    fclose(f); if(n<40||n>UINT32_MAX){fprintf(stderr,"invalid length\n");return 2;}
    uint64_t check=1;for(int i=0;i<10000;i++)check=step(0,check); assert(check==1043618065ULL);
    unsigned train=(unsigned)(n/4), ones=0;for(unsigned i=0;i<train;i++)ones+=bits[i];int majority=2ULL*ones>=train;
    printf("{\"events\":%zu,\"train\":%u,\"test\":%zu,\"seeds_per_family\":%llu,\"train_majority\":%d,\"models\":[\n",n,train,n-train,(unsigned long long)budget,majority);
    for(int family=0;family<2;family++){
        Result best[3]={{0}};
        #pragma omp parallel
        {
            Result local[3]={{0}};
            #pragma omp for schedule(static)
            for(uint64_t seed=1;seed<=budget;seed++){
                Result r[3];unsigned same[3];score(family,seed,bits,train,0,r,same,majority);
                for(int j=0;j<3;j++)if(5ULL*r[j].n>=3ULL*train&&better(r[j],local[j]))local[j]=r[j];
            }
            #pragma omp critical
            {for(int j=0;j<3;j++)if(better(local[j],best[j]))best[j]=local[j];}
        }
        for(int j=0;j<3;j++){
            Result t[3],v[3];unsigned ts[3],vs[3];score(family,best[j].seed,bits,train,0,t,ts,majority);score(family,best[j].seed,bits,(unsigned)n,train,v,vs,majority);
            assert(t[j].hits==best[j].hits&&t[j].n==best[j].n);
            printf("%s{\"family\":\"%s\",\"mode\":\"%s\",\"seed\":%llu,\"fit\":",family||j?",\n":"",families[family],names[j],(unsigned long long)best[j].seed);
            print_result(t[j],train,ts[j]);printf(",\"test\":");print_result(v[j],(unsigned)n-train,vs[j]);printf("}");
        }
        fprintf(stderr,"completed %s\n",families[family]);
    }
    printf("\n],\"note\":\"Historical replay, not unseen prospective data; no claim to recover the original WordPerfect algorithm.\"}\n");free(bits);return 0;
}
