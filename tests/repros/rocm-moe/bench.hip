#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <ctranslate2/ops/moe_experts.h>
#include <ctranslate2/ops/gather.h>
#include <ctranslate2/ops/gemm.h>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <algorithm>
#include <cmath>
using namespace ctranslate2;
namespace ctranslate2::cuda { hipStream_t get_cuda_stream(); bool use_true_fp16_gemm(); }
constexpr int tile=16;
#define CHECK(x) do {auto rc=(x);if(rc!=hipSuccess)throw std::runtime_error(hipGetErrorString(rc));}while(0)
#include <kernels.h>
using H=_Float16;
using V=H __attribute__((ext_vector_type(16)));
using F=float __attribute__((ext_vector_type(8)));
// gfx11 wave32, one 16x16 product per wave. Aligned test dimensions only.
template<bool gate>
__global__ void project(const H* x,const H*const* table,const int* perm,const int* offsets,const int* tiles,H* y,int E,int K,int n,int k){
 int t=blockIdx.y;
 if(t>=tiles[E]) return;
 int e=0,l=E;
 while(e+1<l){int p=(e+l)/2;if(t<tiles[p])l=p;else e=p;}
 int row=offsets[e]+(t-tiles[e])*16, end=offsets[e+1];
 int lane=threadIdx.x%16;
 int tid=threadIdx.x, warp=tid/32;
 int r=row+tid/16;
 int src=r<end?(gate?perm[r]/K:r):0;
 const H* b=table[3*e+(gate?0:2)];
 const H* c=table[3*e+1];
 __shared__ __align__(32) H X[16][16],B[64][16],C[gate?64:1][16];
 __shared__ float G[1024],U[gate?1024:1];
 F g={},u={};
 for(int i=0;i<k;i+=16){
   int j=i+lane;
   X[tid/16][lane]=r<end?x[src*k+j]:H(0);
   for(int q=tid/16;q<64;q+=16){
     int pos=(blockIdx.x*64+q)*k+j;
     B[q][lane]=b[pos];
     if(gate) C[q][lane]=c[pos];
   }
   __syncthreads();
   if(warp<4){
     V v=*reinterpret_cast<V*>(X[lane]);
     g=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v,*reinterpret_cast<V*>(B[warp*16+lane]),g);
     if(gate)u=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v,*reinterpret_cast<V*>(C[warp*16+lane]),u);
   }
   __syncthreads();
 }
 if(warp<4)for(int i=0;i<8;i++){
   int pos=(2*i+(tid/16)%2)*64+warp*16+lane;
   G[pos]=g[i];if(gate)U[pos]=u[i];
 }
 __syncthreads();
 for(int i=tid;i<1024;i+=256){
   int rr=row+i/64;
   if(rr<end)y[rr*n+blockIdx.x*64+i%64]=gate?swiglu<H>(G[i],U[i]):H(G[i]);
 }
}
__global__ void tokens(const int* p,int* dst,int n,int k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)dst[i]=p[i]/k;
}
__global__ void fill(H* p,int size,unsigned seed,float scale){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<size){
 unsigned v=i+seed*1234567u;
 v^=v>>16;v*=0x7feb352d;v^=v>>15;v*=0x846ca68b;v^=v>>16;
 p[i]=H((float(v)*4.656613e-10f-1)*scale);
 }
}
int main(int argc,char**argv){
 const auto G=Device::CUDA;const auto D=DataType::FLOAT16;
 auto s=cuda::get_cuda_stream();
 auto sync=[&]{CHECK(hipGetLastError());CHECK(hipStreamSynchronize(s));};
 hipDeviceProp_t prop; CHECK(hipGetDeviceProperties(&prop,0));
 std::cerr<<prop.name<<" "<<prop.gcnArchName<<" true_fp16="<<cuda::use_true_fp16_gemm()<<"\n";
 std::cout<<"experts,k,h,w,rows,active,maxabs,relL2,wmma_ms,ct2_ms,wmma_proj_ms,ct2_proj_ms,route_sync_ms"<<std::endl;
 int N=argc>1?atoi(argv[1]):9;
 if(N<1)return 1;
 for(auto [E,K,h,w]:std::vector<std::array<int,4>>{{8,2,4096,14336},{64,4,2048,1408},{128,8,2048,768}}){
 std::vector<std::array<StorageView,3>> dev(E);
 std::vector<ops::MoeExperts::Expert> experts(E);
 std::vector<const void*> ptr;
 for(int e=0;e<E;e++)for(int i=0;i<3;i++){
   auto& v=dev[e][i];v=StorageView({i==2?h:w,i==2?w:h},D,G);
   fill<<<(v.size()+255)/256,256,0,s>>>((H*)v.buffer(),v.size(),1+3*e+i,1.f/sqrtf(v.dim(1)));
   experts[e].weights[i]=&v;ptr.push_back(v.buffer());
 }
 StorageView table({int(ptr.size()*sizeof(void*))},DataType::INT8,G);
 CHECK(hipMemcpyAsync(table.buffer(),ptr.data(),ptr.size()*sizeof(void*),hipMemcpyHostToDevice,s));
 sync();
 for (int rows : {1, 4, 8}) {
   StorageView input({rows,h},D,G), router({E,h},DataType::FLOAT32,G);
   StorageView logits({rows,E},DataType::FLOAT32,G);
   fill<<<(input.size()+255)/256,256,0,s>>>((H*)input.buffer(),input.size(),987,1.f);
   auto tmp=StorageView({E,h},D,G);
   fill<<<(tmp.size()+255)/256,256,0,s>>>((H*)tmp.buffer(),tmp.size(),111,1.f/sqrtf(h));
   router=tmp.to_float32();
   auto warp = [&] { ops::MoeRouter()(input, router, logits); };
   auto gemm = [&] { ops::Gemm(1, 0, false, true)(input.to_float32(), router, logits); };
   warp();sync();auto ref=logits.to_vector<float>();
   gemm();sync();auto val=logits.to_vector<float>();
   float mx=0;
   for(int j=0;j<rows*E;++j)mx=std::max(mx,std::abs(ref[j]-val[j]));
   if(!(mx<1e-4f))return 4;
   std::vector<double> times[2];
   for(int j=-2;j<N;++j)for(int q=0;q<2;++q){
     int i=(j+q+2)%2;
     auto t=std::chrono::steady_clock::now();
     for(int r=0;r<100;++r){if(i)gemm();else warp();}
     sync();
     if(j>=0)times[i].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/100);
   }
   std::cout<<"router,"<<E<<","<<h<<","<<rows<<","<<mx;
   for(auto& v:times){std::sort(v.begin(),v.end());std::cout<<","<<v[N/2];}
   std::cout<<std::endl;
 }
 const ops::MoeExperts routed(experts);
 for(int R:{32,128,512}){
 int A=R*K,B=(A+255)/256;
 StorageView x({R,h},D,G),mid({A,w},D,G),y({A,h},D,G),out({R,h},D,G),packed(D,G);
 fill<<<(x.size()+255)/256,256,0,s>>>((H*)x.buffer(),x.size(),987,1.f);
 std::mt19937 rng(42);std::vector<int> choices(E),idx;
 std::iota(choices.begin(),choices.end(),0);
 for(int i=0;i<R;i++){std::shuffle(choices.begin(),choices.end(),rng);idx.insert(idx.end(),choices.begin(),choices.begin()+K);}
 auto ids=StorageView({R,K},idx).to(G); auto wt=StorageView({R,K},1.f/K).to(G);
 StorageView plan({3*E+2+2*A},DataType::INT32,G),tok({A},DataType::INT32,G);
 int *cur=plan.data<int>(),*off=cur+E,*tiles=off+E+1,*perm=tiles+E+1,*inv=perm+A;
 std::vector<int> host(E+1);
 auto route=[&]{
 CHECK(hipMemsetAsync(cur,0,E*sizeof(int),s));
 count_routes<<<B,256,0,s>>>(ids.data<int>(),cur,A,E);
 plan_tiles<<<1,1,0,s>>>(cur,off,tiles,E);
 group_routes<<<B,256,0,s>>>(ids.data<int>(),cur,perm,inv,A,E);
 };
 auto read=[&]{
 CHECK(hipMemcpyAsync(host.data(),off,(E+1)*sizeof(int),hipMemcpyDeviceToHost,s));sync();
 };
 auto gather=[&]{
 tokens<<<B,256,0,s>>>(perm,tok.data<int>(),A,K);
 ops::Gather()(x,tok,packed);
 };
 auto blas=[&]{
 for(int e=0;e<E;e++){
 int m=host[e+1]-host[e]; if(!m)continue;
 StorageView src({m,h},packed.data<float16_t>()+host[e]*h,G);
 StorageView dst({m,h},y.data<float16_t>()+host[e]*h,G);
 experts[e](src,dst);
 }};
 auto mma=[&]{
 auto p=(const H*const*)table.buffer();
 int t=A/16+std::min(A,E);
 project<true><<<dim3(w/64,t),256,0,s>>>((H*)x.buffer(),p,perm,off,tiles,(H*)mid.buffer(),E,K,w,h);
 project<false><<<dim3(h/64,t),256,0,s>>>((H*)mid.buffer(),p,perm,off,tiles,(H*)y.buffer(),E,K,h,w);
 };
 auto finish=[&]{
 combine<<<(R*h+255)/256,256,0,s>>>((H*)y.buffer(),ids.data<int>(),wt.data<float>(),inv,(H*)out.buffer(),R*h,h,K,E);
 };
 auto run=[&](int i){
 if(i==0){route();mma();finish();}
 if(i==1)routed(x,ids,wt,out);
 if(i==2)mma();
 if(i==3)blas();
 if(i==4){route();gather();read();}
 sync();
 };
 run(0);auto a=out.to(Device::CPU).to(DataType::FLOAT32);
 run(4);run(1);auto b=out.to(Device::CPU).to(DataType::FLOAT32);
 double err=0,ref=0,mx=0;
 for(int i=0;i<R*h;i++){double v=a.data<float>()[i],diff=v-b.data<float>()[i];err+=diff*diff;ref+=v*v;mx=std::max(mx,std::abs(diff));}
 double rel=sqrt(err/ref);
 if(!(rel<0.002)){std::cerr<<"mismatch "<<mx<<" "<<rel<<std::endl;return 2;}
 int active=0;for(int i=0;i<E;i++)active+=host[i+1]>host[i];
 std::vector<double> times[5];
 for(int j=-2;j<N;j++)for(int q=0;q<5;q++){
 int i=(q+j+5)%5;
 auto t=std::chrono::steady_clock::now();run(i);
 if(j>=0)times[i].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
 }
 std::cout<<E<<","<<K<<","<<h<<","<<w<<","<<R<<","<<active<<","<<mx<<","<<rel;
 for(auto& v:times){std::sort(v.begin(),v.end());std::cout<<","<<v[N/2];}
 std::cout<<std::endl;
 }
 }
}
