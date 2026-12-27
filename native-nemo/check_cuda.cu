// CUDA correctness guard. Compile with the pinned GGML cache primitives and
// the exact Wizza headers that the inference worker uses.
// Verifies bit-exact cache lookup across ALL speculative decode widths (tokens 1..8, n=10..80)
// and exact DMA page copies across all 900 ordered storage width pairs.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cstring>
#define OK(call) do {auto err=(call);if(err!=cudaSuccess){fprintf(stderr,"CUDA %d %s\n",__LINE__,cudaGetErrorString(err));exit(2);}}while(0)
#define WARP_SIZE 32
#define GGML_CUDA_RESTRICT __restrict__
#define CUDA_CACHE_SHARE_MAX_TOKENS 8
#define ggml_cuda_pdl_lc() ((void)0)
#define ggml_cuda_pdl_sync() ((void)0)
#include "nc-reference.cuh"
#include "wizza-nc-lookup.cuh"

struct Cache {
    int map[1536], keys[96], prev[96], next[96], list[96], head[8], tail[8], filled, log[260];
    float crf[1536];
    int64_t last[1536], clock[5];
    float decay[8200];
    int out[512];
    cache_state view(){
        return {map,keys,prev,next,list,head,tail,&filled,log,crf,last,clock,decay,512,3,96,8,8192,128};
    }
};
static void lookup(){
    Cache initial{};
    std::fill_n(initial.map,1536,-1); std::fill_n(initial.keys,96,-1);
    std::fill_n(initial.last,1536,-1); std::fill_n(initial.head,8,-1); std::fill_n(initial.tail,8,-1);
    initial.head[0]=0;initial.tail[0]=95;
    for(int i=0;i<96;i++){initial.prev[i]=i-1;initial.next[i]=i==95?-1:i+1;}
    for(int i=0;i<8192;i++) initial.decay[i]=exp2f(-i/128.f);
    for(int i=0;i<8;i++) initial.decay[i+8192]=float(1<<i);
    Cache *a,*b;
    OK(cudaMalloc(&a,sizeof(Cache))); OK(cudaMalloc(&b,sizeof(Cache)));
    OK(cudaMemcpy(a,&initial,sizeof(Cache),cudaMemcpyHostToDevice));
    OK(cudaMemcpy(b,&initial,sizeof(Cache),cudaMemcpyHostToDevice));
    int *ids;
    OK(cudaMalloc(&ids,128*sizeof(int)));
    uint32_t seed=7;
    for(int r=0;r<512;r++){
        // Sweep ALL token widths 1..8 (n=10..80, spanning 1..3 warp chunks) + duplicates & cold/hot mixes.
        int tokens=1+(r%8), n=10*tokens, il=(r/8)%3, choices[128];
        for(int i=0;i<n;i++){
            seed=1664525u*seed+1013904223u;
            choices[i]=int((seed>>8)%(r%5 ? 64 : 512));
        }
        OK(cudaMemcpy(ids,choices,n*sizeof(int),cudaMemcpyHostToDevice));
        cache_assign<<<1,256,8192>>>(ids,a->out,nullptr,a->view(),il,n,tokens,0,0);
        wizza_nc_lookup<<<1,32>>>(ids,b->out,b->view(),il,n,tokens);
        cache_book<<<1,256>>>(a->view(),il);
        cache_book<<<1,256>>>(b->view(),il);
        Cache one,two;
        OK(cudaMemcpy(&one,a,sizeof(Cache),cudaMemcpyDeviceToHost));
        OK(cudaMemcpy(&two,b,sizeof(Cache),cudaMemcpyDeviceToHost));
        if(memcmp(&one,&two,sizeof(Cache))){fprintf(stderr,"lookup mismatch at %d (tokens=%d n=%d)\n",r,tokens,n);exit(3);}
    }
    OK(cudaFree(ids));OK(cudaFree(a));OK(cudaFree(b));
}
int main(){
    cudaDeviceProp p{};
    OK(cudaGetDeviceProperties(&p,0));
    lookup();
    constexpr int cap=128, limit=6144*4;
    unsigned char *src,*gpu;
    int *ids;
    OK(cudaHostAlloc(&src,cap*limit,cudaHostAllocMapped));
    OK(cudaMalloc(&gpu,cap*limit));
    OK(cudaMalloc(&ids,cap*2*sizeof(int)));
    for(int i=0;i<cap*limit;i++) src[i]=static_cast<unsigned char>(i*43+(i>>8)*19+(i>>16));
    std::vector<unsigned char> result(cap*limit),expect(cap*limit);
    int run=0;
    for(int a : nc_bytes) for(int b : nc_bytes){
        int n=1+(run*23)%128, index[cap*2]={};
        for(int i=0;i<n;i++){
            index[i]=n-1-i;
            index[i+n]=(i+run)%3 ? (37*i)%cap : -1;
        }
        OK(cudaMemcpy(ids,index,2*n*sizeof(int),cudaMemcpyHostToDevice));
        for(int width : {a,b,a/2,b/2}){
            memset(expect.data(),0xab,n*width);
            for(int i=0;i<n;i++) if(index[n+i]>=0)
                memcpy(expect.data()+width*index[i],src+width*index[n+i],width);
            OK(cudaMemset(gpu,0xab,n*width));
            const int ctas = (run & 1) ? 8 : 6;
            if(width%16) cache_fill<<<2,256>>>(ids,(const char*)src,(char*)gpu,n,width);
            else wizza_nc_pages<<<ctas,256>>>(ids,(const char*)src,(char*)gpu,n,width);
            OK(cudaMemcpy(result.data(),gpu,n*width,cudaMemcpyDeviceToHost));
            if(memcmp(result.data(),expect.data(),n*width)){fprintf(stderr,"page mismatch %d\n",run);return 4;}
        }
        ++run;
    }
    OK(cudaFreeHost(src));OK(cudaFree(gpu));OK(cudaFree(ids));
    printf("WIZZA_NC_OK sm=%d pairs=%d lookup=512\n",p.major*10+p.minor,run);
}
