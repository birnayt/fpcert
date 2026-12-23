// Standalone instruction-level probes. No model weights or upstream repository required.
// nvcc -O3 -arch=sm_120a -Xptxas=-v blackwell.cu -o blackwell && ./blackwell
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); exit(2); } } while (0)

__device__ unsigned pack(float x) {
  unsigned word;
  asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %1; "
               "mov.b32 %0, {b, b, b, b}; }" : "=r"(word) : "f"(x));
  return word & 255;
}

struct Result {
  float scale, before, fixed;
  unsigned raw, by_max, by_scale;
};

__global__ void probe(const float *params, Result *r) {
  const int i = threadIdx.x;
  const float amax = params[3*i], lane = params[3*i+1], x = params[3*i+2];
  // The global scale is 1. Compare a zero lane against its block maximum.
  const float s = float(__nv_fp8_e4m3(amax / 6.0f));
  float inv;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(s));
  r[i].scale = s;
  r[i].raw = pack(__fmul_rn(lane,inv));
  r[i].by_max = pack(__fmul_rn(lane,amax != 0.f ? inv : 0.f));
  r[i].by_scale = pack(__fmul_rn(lane,s != 0.f ? inv : 0.f));
  // Eight identical selected logits. Compute scores independently in FP32.
  const float orig = sqrtf(logf(__fadd_rn(1.f,expf(x))));
  const float z = expf(-fabsf(x)), u = __fadd_rn(1.f,z);
  const float ratio = u == 1.f ? 1.f : logf(u)/(u-1.f);
  const float score = x <= 0.f ? expf(0.5f*x)*sqrtf(ratio) : sqrtf(x+z*ratio);
  r[i].before = __fdiv_rn(orig,8.f*orig);
  r[i].fixed = __fdiv_rn(score,8.f*score+1e-20f);
}

int main() {
  cudaDeviceProp p;
  CUDA(cudaGetDeviceProperties(&p,0));
  int driver, runtime;
  CUDA(cudaDriverGetVersion(&driver));
  CUDA(cudaRuntimeGetVersion(&runtime));
  printf("GPU %s sm_%d%d driver_api=%d runtime=%d\n",p.name,p.major,p.minor,driver,runtime);
  const float cases[][3] = {{0.f,0.f,-17.f},{0x1p-10f,0.f,-22.f},{6.f,6.f,1.f},{6.f,0.f,-250.f}};
  constexpr int N = sizeof(cases)/sizeof(cases[0]);
  Result h[N], *d;
  float *inputs;
  CUDA(cudaMalloc(&d,sizeof(h)));
  CUDA(cudaMalloc(&inputs,sizeof(cases)));
  CUDA(cudaMemcpy(inputs,cases,sizeof(cases),cudaMemcpyHostToDevice));
  probe<<<1,N>>>(inputs,d);
  CUDA(cudaGetLastError());
  CUDA(cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost));
  const unsigned expected[N][3]={{0x77,0,0},{0x77,0x77,0},{0x77,0x77,0x77},{0,0,0}};
  int failed = 0;
  for (int i=0;i<N;i++) {
    Result r=h[i];
    const float ref=i==3?0.f:0.125f;
    const bool ok=r.raw==expected[i][0] && r.by_max==expected[i][1] && r.by_scale==expected[i][2]
        && r.scale==(i<2?0.f:1.f) && (i==2 ? r.before==ref : std::isnan(r.before))
        && std::isfinite(r.fixed) && std::fabs(r.fixed-ref)<1e-6f;
    printf("max=%g lane=%g scale=%g raw=0x%02x vecMax=0x%02x SFValue=0x%02x logit=%g original=%g compensated=%g %s\n",
        cases[i][0],cases[i][1],r.scale,r.raw,r.by_max,r.by_scale,cases[i][2],r.before,r.fixed,ok?"PASS":"FAIL");
    failed += !ok;
  }
  CUDA(cudaFree(inputs));
  CUDA(cudaFree(d));
  return failed ? 1 : 0;
}
