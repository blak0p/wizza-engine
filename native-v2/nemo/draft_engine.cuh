bool draft = false;
half *dkv[5]{};
float *taps = nullptr;
int *candidates = nullptr, *draft_map = nullptr;
cudaGraphExec_t drafter[3]{}, commits[B]{};
int capacity(int i) { return i == 4 ? ctx : 4096; }

void inject_prefix(int n) {
    int saved=lanes;
    lanes=n;
    last=nullptr;
    prefix="d.";
    auto x=tmp, enc=x+n*P, kv=enc+n*P;
    scatter_taps<<<dim3(60,n),256,0,stream>>>(taps,x);
    mm("fc",x,kv);
    norm<<<grid(1),256,0,stream>>>(kv,nullptr,f("enc.output_norm.weight"),enc,E,1e-6f);
    // All five layers project the same committed hidden states. Launch
    // these ten independent projections together for the compact Q4_0 pack.
    DraftKV matrices{};
    bool fused=true;
    for(int i=0;i<5;i++) {
        prefix="d.blk."+to_string(i)+".";
        matrices.w[2*i]=wt("attn_k.weight");
        matrices.w[2*i+1]=wt("attn_v.weight");
        fused=fused && matrices.w[2*i].type==2 && matrices.w[2*i+1].type==2;
    }
    if(fused) {
        quant<<<grid(E/256),256,0,stream>>>(enc,quantbuf,E);
        project_draft_kv<<<grid(128,10),256,0,stream>>>(matrices,quantbuf,kv);
    }
    for(int i=0;i<5;i++) {
        prefix="d.blk."+to_string(i)+".";
        float *k=kv+(fused ? 2048*i:0);
        if(!fused) {
            mm("attn_k",enc,k);
            mm("attn_v",enc,k+1024);
        }
        dn<<<grid(8),128,0,stream>>>(k,f("attn_k_norm.weight"),step,0,i<4);
        inject_kv<<<grid(8),256,0,stream>>>(dkv[i],capacity(i),step,k,k+1024);
    }
    last=nullptr;
    lanes=saved;
}

void draft_graph(int window) {
    last=nullptr;
    lanes=B;
    auto T=[&](int i){return tmp+i*B*P;};
    float *x=T(0), *normalized=T(1), *dyn=T(2), *y=T(3), *q=T(4), *k=T(5),
          *v=T(6), *a=T(7), *o=T(8);
    prefix="";
    for(int t=0;t<B;t++)
        embed_any<<<12,256,0,stream>>>(wt("token_embd.weight"),candidates+t,x+t*P,1);
    for(int l=0;l<5;l++) {
        prefix="d.blk."+to_string(l)+".";
        for(string part: {"attn","ffn"}) {
            norm<<<grid(1),256,0,stream>>>(x,nullptr,f(part+"_norm.weight"),normalized,E,1e-6f);
            mm(part+"_conv_proj",normalized,dyn);
            auto base=f(part+"_conv_base");
            temporal<<<dim3(12,B),256,0,stream>>>(normalized,base,dyn,y,0);
            if(part=="attn") {
                mm("attn_q",y,q);
                mm("attn_k",y,k);
                mm("attn_v",y,v);
                dn<<<grid(24),128,0,stream>>>(q,f("attn_q_norm.weight"),step,1,l<4);
                dn<<<grid(8),128,0,stream>>>(k,f("attn_k_norm.weight"),step,1,l<4);
                df_attention<<<dim3(24,B),256,0,stream>>>(dkv[l],capacity(l),step,q,k,v,a,l<4);
                mm("attn_output",a,o);
            } else {
                mm("ffn_up",y,a);
                mm("ffn_gate",y,q);
                swiglu<<<grid(48),256,0,stream>>>(a,q);
                mm("ffn_down",a,o);
            }
            temporal<<<dim3(12,B),256,0,stream>>>(o,base,dyn,x,1);
        }
    }

    // The checkpoint attends over the full four-position block. Prune only
    // output heads and verification rows, never its internal attention.
    lanes=window;
    last=nullptr;
    prefix="d.";
    norm<<<grid(1),256,0,stream>>>(x+P,nullptr,f("output_norm.weight"),normalized,E,1e-6f);
    mm("selector_hidden",normalized,y);
    prefix="";
    float *logits=T(4);
    constexpr int DRAFT_ROWS=CORE+EXTRA;
    mm("output",normalized,logits,0,DRAFT_ROWS);
    auto first=reinterpret_cast<Key*>(T(0));
    auto second=reinterpret_cast<Key*>(T(1));
    int *ids32=candidates+B+3;
    draft_rank<true,V><<<dim3(DRAFT_ROWS/1024,window),128,0,stream>>>(logits,nullptr,first,nullptr);
    draft_rank<false,DRAFT_ROWS/32><<<dim3(DRAFT_ROWS/32768,window),128,0,stream>>>(nullptr,first,second,nullptr);
    draft_rank<false,DRAFT_ROWS/1024><<<dim3(1,window),128,0,stream>>>(nullptr,second,nullptr,ids32);
    prefix="d.";
    int *global_ids=ids32+32*(B-1);
    map_choices<<<window,32,0,stream>>>(ids32,draft_map,global_ids);
    auto successor=T(2), previous=T(0), bonus=T(1);
    embed_any<<<dim3(1,32*window),256,0,stream>>>(wt("selector_successor.weight"),global_ids,successor,1);
    for(int t=0;t<window;++t) {
        embed_any<<<1,256,0,stream>>>(wt("selector_predecessor.weight"),candidates+t,previous,1);
        pairwise<<<32,256,0,stream>>>(y+t*P,previous,successor+t*32*256,bonus);
        draft_choice<<<1,32,0,stream>>>(logits+t*V,ids32+t*32,bonus,global_ids+t*32,candidates+t+1,reinterpret_cast<float*>(candidates+B+t));
    }
    lanes=1;
    last=nullptr;
}
void finish_capture(cudaGraphExec_t &exec) {
    cudaGraph_t graph;
    CU(cudaStreamEndCapture(stream,&graph));
    auto result=cudaGraphInstantiate(&exec,graph,0);
    CU(cudaGraphDestroy(graph));
    CU(result);
}
int propose(int anchor,int *out,int window=B-1,bool adaptive=false) {
    if (!draft || pending || pos<1 || anchor<0 || anchor>=V || window<1 || window>=B)
        throw runtime_error("invalid DFlash2 request");
    auto &g=drafter[window-1];
    if(!g) {
        CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        draft_graph(window);
        finish_capture(g);
    }
    int input[B]={anchor,999,999,999};
    CU(cudaMemcpyAsync(candidates,input,sizeof(input),cudaMemcpyHostToDevice,stream));
    CU(cudaGraphLaunch(g,stream));
    // Transfer just the proposed ids and their confidence, once per graph.
    Proposals &result=*host_draft;
    static_assert(sizeof(result)==6*sizeof(int));
    CU(cudaMemcpyAsync(&result,candidates+1,sizeof(result),cudaMemcpyDeviceToHost,stream));
    wait_target();
    float cumulative=1.f;
    for(int i=0;i<window;i++) {
        cumulative*=result.prob[i];
        // Only choose how many positions to verify. A low-confidence anchor
        // falls back to a regular target step, with the same sampler state.
        if(adaptive && !(cumulative>=0.50f)) return i;
        out[i]=result.ids[i];
    }
    return window;
}
