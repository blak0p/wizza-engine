# Emit CUDA adapters from the same Native v2 quant tables and scalar reference.
from pathlib import Path
import re
def generate(engine,dest):
    source=(engine/'src/quant/dequant.cpp').read_text('utf8')
    defs=(engine/'include/wizza/quant/wizza-quant-common.h').read_text('utf8')
    grid=defs.split('GGML_TABLE_BEGIN(uint64_t, iq1s_grid, NGRID_IQ1S)')[1].split('GGML_TABLE_END')[0]
    text=source[source.index('static inline void get_scale_min_k4'):source.index('bool can_dequant')].rsplit('}  // namespace',1)[0].strip()
    text=text.replace('static inline void','__device__ inline void').replace('\nvoid dequant_', '\n__device__ void dequant_').replace('WIZZA_RESTRICT','__restrict__')
    text=re.sub(r'assert\([^;]*\);','',text)
    text=text.replace('std::memcpy','memcpy')
    for name in ('q4_1','q5_1','q2_K','q4_K','q5_K'):
        i=text.index('void dequant_'+name+'(')
        j=text.index('\n}',i)
        text=text[:i]+text[i:j].replace('x[i].d','x[i].data.d').replace('x[i].m','x[i].data.m')+text[j:]
    codes={2:'q4_0',3:'q4_1',6:'q5_0',7:'q5_1',8:'q8_0',10:'q2_K',11:'q3_K',12:'q4_K',13:'q5_K',14:'q6_K',16:'iq2_xxs',17:'iq2_xs',18:'iq3_xxs',19:'iq1_s',20:'iq4_nl',21:'iq3_s',22:'iq2_s',23:'iq4_xs',29:'iq1_m',39:'mxfp4',40:'nvfp4',42:'q2_0'}
    out="""// Generated from Wizza's MIT-licensed Native v2 dequant.cpp and wizza-quant-common.h.
__device__ const uint64_t iq1s_grid[NGRID_IQ1S]={""" + grid + """};
__device__ inline float fp16_to_fp32(half x){return float(x);}
__device__ inline float fp16_to_fp32(uint16_t x){return float(__ushort_as_half(x));}
__device__ inline float e8m0_to_fp32_half(uint8_t x){return __uint_as_float(x<2?(0x00200000u<<x):((unsigned(x)-1)<<23));}
__device__ inline float ue4m3_to_fp32(uint8_t x){
 if(!x || x==127)return 0;
 int e=(x>>3)&15,m=x&7;
 return .5f*(e==0?ldexpf(float(m),-9):ldexpf(1.f+float(m)/8.f,e-7));
}
""" + text + """
__device__ void decode_block(int type,const unsigned char *p,float *y,int n){
 switch(type){
"""
    for code,name in codes.items():
        out+=f' case {code}: dequant_{name}((const block_{name}*)p,y,n);break;\n'
    out+="""
 case 0:y[0]=*(const float*)p;break;
 case 1:y[0]=float(*(const half*)p);break;
 case 30:y[0]=__uint_as_float(unsigned(*(const uint16_t*)p)<<16);break;
 case 41:for(int j=0;j<128;j++)y[j]=float(*(const half*)p)*(((p[2+j/8]>>(j%8))&1)?1:-1);break;
 case 43:{unsigned v=*p&127;int e=v>>3,m=v&7;y[0]=(*p&128?-1.f:1.f)*(e?ldexpf(1.f+float(m)/8,e-7):ldexpf(float(m),-9));break;}
 case 35:{
  float d=float(*(const half*)(p+64));
  for(int j=0;j<256;j++) y[j]=d*(int((p[(j/128)*32+j%32]>>(2*((j/32)%4)))&3)-1);
  break;
 }
 case 34:case 143:{
  int q=n==256?48:24,h=n/64,k=0;
  float d=float(*(const half*)(p+q+h));
  for(int w=n==256?32:16;w>=h;w=w>h*4?w/2:h){
   int mul=1;
   for(int i=0;i<(w==h?4:5);i++,mul*=3)
    for(int j=0;j<w;j++)*y++=d*(int((uint8_t(p[k+j]*mul)*3)>>8)-1);
   k+=w;
   if(w==h)break;
  }
  break;
 }
 default:asm("trap;");
 }
}
"""
    dest.write_text(out,encoding='utf8')
