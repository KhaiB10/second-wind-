// attn_bench.cu: why is INT8 attention slow on Pascal, and what fixes it?
//
// Standalone: needs only nvcc 12.x (CUDA 13 cannot build for sm_61). No PyTorch, no ComfyUI, no model download.
// The kernel is attn_k2 from ../attn.py (INT8 scores, float blend) with three things turned into switches:
//
//   BN  keys fetched per trip (32 = original, 16 = smaller tray)
//   GH  values stored as 16-bit floats in GPU memory      -> fewer bytes fetched
//   SH  values stored as 16-bit floats in shared memory   -> smaller block, so more blocks fit on each SM
//   NB  blocks per SM we ask the compiler to leave room for, by using fewer registers
//
// Two things cap how many blocks share an SM: shared memory (96 KB) and registers (64k). The original kernel uses
// 38.4 KB and up to 128 registers x 256 threads, so BOTH caps say 2. Shrinking shared memory alone cannot help; NB is needed too.
// Splitting GH from SH matters: together they would tell us "it got faster" but not why.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error, line %d: %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

constexpr int BM = 64;    // queries per block
constexpr int HD = 128;   // head size
constexpr int DW = 32;    // 128 INT8 values packed into 32 ints

template <int BN, bool GH, bool SH, int NB, bool PAIR = false>
__global__ void __launch_bounds__(256, NB) attn(const int* __restrict__ Q, const int* __restrict__ K, const float* __restrict__ qs,
                     const float* __restrict__ ks, const void* __restrict__ V, float* __restrict__ O, int L, float sm) {
  constexpr int CPT = BN / 16;                    // key columns per thread when scoring
  constexpr int KPT = BN / 4;                     // keys per thread in the softmax
  constexpr int VW = SH ? HD / 2 + 1 : HD + 1;    // one row of values in shared memory, in 4-byte words
  __shared__ int Qs[BM][DW + 1];
  __shared__ int Ks[BN][DW + 1];
  __shared__ float Ss[BM][BN + 1];
  __shared__ float m_s[BM], l_s[BM], a_s[BM];
  __shared__ int Vs[BN][VW];
  const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
  const int bh = blockIdx.y, q0 = blockIdx.x * BM;
  const long base = (long)bh * L;

  for (int i = tid; i < BM * (DW / 4); i += 256) {
    int r = i / (DW / 4), w = (i % (DW / 4)) * 4, row = q0 + r;
    int4 v = row < L ? reinterpret_cast<const int4*>(Q + (base + row) * DW)[w / 4] : make_int4(0, 0, 0, 0);
    Qs[r][w] = v.x; Qs[r][w + 1] = v.y; Qs[r][w + 2] = v.z; Qs[r][w + 3] = v.w;
  }
  if (tid < BM) { m_s[tid] = -INFINITY; l_s[tid] = 0.f; }
  float qsc[4], o[4][8];
  for (int i = 0; i < 4; i++) { int row = q0 + ty * 4 + i; qsc[i] = row < L ? qs[base + row] * sm : 0.f; }
  for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) o[i][j] = 0.f;
  __syncthreads();

  for (int k0 = 0; k0 < L; k0 += BN) {
    // 1. fetch the next BN keys and values
    for (int i = tid; i < BN * (DW / 4); i += 256) {
      int r = i / (DW / 4), w = (i % (DW / 4)) * 4, row = k0 + r;
      int4 v = row < L ? reinterpret_cast<const int4*>(K + (base + row) * DW)[w / 4] : make_int4(0, 0, 0, 0);
      Ks[r][w] = v.x; Ks[r][w + 1] = v.y; Ks[r][w + 2] = v.z; Ks[r][w + 3] = v.w;
    }
    if (GH) {
      for (int i = tid; i < BN * (HD / 8); i += 256) {        // 16 bytes = 8 halves
        int r = i / (HD / 8), h = i % (HD / 8), row = k0 + r;
        int4 v = row < L ? reinterpret_cast<const int4*>((const __half*)V + (base + row) * HD)[h] : make_int4(0, 0, 0, 0);
        int p[4] = {v.x, v.y, v.z, v.w};
        for (int b = 0; b < 4; b++) {
          if (SH) Vs[r][h * 4 + b] = p[b];
          else {
            __half2 x = *reinterpret_cast<__half2*>(&p[b]);
            reinterpret_cast<float*>(Vs[r])[h * 8 + b * 2] = __low2float(x);
            reinterpret_cast<float*>(Vs[r])[h * 8 + b * 2 + 1] = __high2float(x);
          }
        }
      }
    } else {
      for (int i = tid; i < BN * (HD / 4); i += 256) {        // 16 bytes = 4 floats
        int r = i / (HD / 4), h = i % (HD / 4), row = k0 + r;
        float4 v = row < L ? reinterpret_cast<const float4*>((const float*)V + (base + row) * HD)[h] : make_float4(0, 0, 0, 0);
        if (SH) {
          __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
          Vs[r][h * 2] = *reinterpret_cast<int*>(&a); Vs[r][h * 2 + 1] = *reinterpret_cast<int*>(&b);
        } else {
          float* d = reinterpret_cast<float*>(Vs[r]) + h * 4;
          d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
        }
      }
    }
    __syncthreads();

    // 2. scores in INT8: __dp4a does four byte-products per instruction
    {
      int acc[4][CPT];
      for (int i = 0; i < 4; i++) for (int j = 0; j < CPT; j++) acc[i][j] = 0;
#pragma unroll 8
      for (int w = 0; w < DW; w++) {
        int qa[4], kb[CPT];
        for (int i = 0; i < 4; i++) qa[i] = Qs[ty * 4 + i][w];
        for (int j = 0; j < CPT; j++) kb[j] = Ks[tx * CPT + j][w];
        for (int i = 0; i < 4; i++) for (int j = 0; j < CPT; j++) acc[i][j] = __dp4a(qa[i], kb[j], acc[i][j]);
      }
      for (int j = 0; j < CPT; j++) {
        int c = tx * CPT + j, col = k0 + c;
        float ksc = col < L ? ks[base + col] : 0.f;
        for (int i = 0; i < 4; i++) Ss[ty * 4 + i][c] = col < L ? (float)acc[i][j] * qsc[i] * ksc : -INFINITY;
      }
    }
    __syncthreads();

    // 3. running softmax, 4 threads per query
    {
      int r = tid / 4, part = tid % 4;
      float mx = -INFINITY;
      for (int c = 0; c < KPT; c++) mx = fmaxf(mx, Ss[r][part * KPT + c]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      float m_old = m_s[r], m_new = fmaxf(m_old, mx), sum = 0.f;
      __syncwarp();
      for (int c = 0; c < KPT; c++) {
        float s = Ss[r][part * KPT + c], p = s == -INFINITY ? 0.f : __expf(s - m_new);
        Ss[r][part * KPT + c] = p; sum += p;
      }
      sum += __shfl_xor_sync(0xffffffff, sum, 1); sum += __shfl_xor_sync(0xffffffff, sum, 2);
      if (part == 0) {
        float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
        a_s[r] = alpha; l_s[r] = l_s[r] * alpha + sum; m_s[r] = m_new;
      }
    }
    __syncthreads();

    // 4. blend the values
    for (int i = 0; i < 4; i++) { float a = a_s[ty * 4 + i]; for (int j = 0; j < 8; j++) o[i][j] *= a; }
#pragma unroll 4
    for (int c = 0; c < BN; c++) {
      float pa[4], vb[8];
      for (int i = 0; i < 4; i++) pa[i] = Ss[ty * 4 + i][c];
      if (PAIR) for (int j = 0; j < 4; j++) {
        int w = Vs[c][tx + 16 * j]; __half2 h = *reinterpret_cast<__half2*>(&w);
        vb[2 * j] = __low2float(h); vb[2 * j + 1] = __high2float(h);
      }
      else for (int j = 0; j < 8; j++)
        vb[j] = SH ? __half2float(reinterpret_cast<const __half*>(Vs[c])[tx + 16 * j])
                   : reinterpret_cast<const float*>(Vs[c])[tx + 16 * j];
      for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) o[i][j] += pa[i] * vb[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; i++) {
    int r = ty * 4 + i, row = q0 + r;
    if (row >= L) continue;
    float inv = 1.f / l_s[r];
    for (int j = 0; j < 8; j++) O[(base + row) * HD + (PAIR ? 2 * (tx + 16 * (j / 2)) + j % 2 : tx + 16 * j)] = o[i][j] * inv;
  }
}

// "Big hands": half as many threads per block, each holding twice the work.
//
// A thread that computes an r x c tile loads r + c numbers from shared memory and gets r * c multiplies out of them.
// The original blends 4 x 8 tiles (12 loads, 32 multiplies) and scores 4 x 2 (6 loads, 8 dp4a). With 128 threads the tiles
// become 8 x 8 (16 loads, 64 multiplies) and 4 x 4 (8 loads, 16 dp4a): the same arithmetic from about a third fewer loads.
// PAIR: with 16-bit values in shared memory, one 4-byte load brings two of them.
// XR: unused extra rows in shared memory. They do no work; they only stop a third block from fitting, so that "third block"
// and "pair loads" can be tested separately.
// PRE: ask for the next tray right after unpacking this one. The data waits in registers, so the block no longer stands
// still for a trip to GPU memory at the start of every tray.
// WL: wider shared-memory loads. Most loads here are broadcasts: 32 threads ask for only 2 to 16 different numbers, so most of
// the 32 lanes come back with copies. Asking for 16 bytes at a time fills them. 1 = scoring only, 2 / 4 = also that many
// attention weights per load in the blend.
template <int BN, bool GH, bool SH, bool PAIR, int XR, int NB, bool PRE = false, int WL = 0>
__global__ void __launch_bounds__(128, NB) attn_wide(const int* __restrict__ Q, const int* __restrict__ K, const float* __restrict__ qs,
                     const float* __restrict__ ks, const void* __restrict__ V, float* __restrict__ O, int L, float sm) {
  static_assert(SH || !PAIR, "pair loads need 16-bit values in shared memory");
  static_assert((GH && SH) || !PRE, "prefetch keeps values packed in 16 bits");
  static_assert(PAIR || WL < 2, "wide weight loads use pair loads for the values");
  constexpr int CPT = BN / 8, KPT = BN / 2, NT = 128, VW = SH ? HD / 2 + 1 : HD + 1;
  constexpr int PD = WL ? 4 : 1;                  // row padding: 16-byte loads need 16-byte aligned rows
  __shared__ __align__(16) int Qs[BM][DW + PD];
  __shared__ __align__(16) int Ks[BN][DW + PD];
  __shared__ __align__(16) float Ss[BM][BN + PD];
  __shared__ float m_s[BM], l_s[BM], a_s[BM];
  __shared__ int Vs[BN + XR][VW];
  const int tid = threadIdx.x;
  const int sy = tid % 16, sx = tid / 16;         // scoring tile: queries sy + 16 i, keys sx * CPT + j
  const int ty = tid / 16, tx = tid % 16;         // blending tile: queries ty * 8 + i, 8 channels spread by 16
  const int bh = blockIdx.y, q0 = blockIdx.x * BM;
  const long base = (long)bh * L;

  for (int i = tid; i < BM * (DW / 4); i += NT) {
    int r = i / (DW / 4), w = (i % (DW / 4)) * 4, row = q0 + r;
    int4 v = row < L ? reinterpret_cast<const int4*>(Q + (base + row) * DW)[w / 4] : make_int4(0, 0, 0, 0);
    Qs[r][w] = v.x; Qs[r][w + 1] = v.y; Qs[r][w + 2] = v.z; Qs[r][w + 3] = v.w;
  }
  if (tid < BM) { m_s[tid] = -INFINITY; l_s[tid] = 0.f; }
  float qsc[4], o[8][8];
  for (int i = 0; i < 4; i++) { int row = q0 + sy + 16 * i; qsc[i] = row < L ? qs[base + row] * sm : 0.f; }
  for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) o[i][j] = 0.f;
  __syncthreads();

  constexpr int NK = BN * (DW / 4) / NT, NV = BN * (HD / 8) / NT;       // 16-byte pieces each thread carries per tray
  int4 nk[NK], nv[NV];
  auto fetch = [&](int k1) {
    for (int a = 0; a < NK; a++) {
      int i = tid + a * NT, row = k1 + i / (DW / 4);
      nk[a] = row < L ? reinterpret_cast<const int4*>(K + (base + row) * DW)[i % (DW / 4)] : make_int4(0, 0, 0, 0);
    }
    for (int a = 0; a < NV; a++) {
      int i = tid + a * NT, row = k1 + i / (HD / 8);
      nv[a] = row < L ? reinterpret_cast<const int4*>((const __half*)V + (base + row) * HD)[i % (HD / 8)] : make_int4(0, 0, 0, 0);
    }
  };
  if (PRE) fetch(0);

  for (int k0 = 0; k0 < L; k0 += BN) {
    if (PRE) {
      for (int a = 0; a < NK; a++) {
        int i = tid + a * NT, r = i / (DW / 4), w = (i % (DW / 4)) * 4; int4 v = nk[a];
        Ks[r][w] = v.x; Ks[r][w + 1] = v.y; Ks[r][w + 2] = v.z; Ks[r][w + 3] = v.w;
      }
      for (int a = 0; a < NV; a++) {
        int i = tid + a * NT, r = i / (HD / 8), w = (i % (HD / 8)) * 4; int4 v = nv[a];
        Vs[r][w] = v.x; Vs[r][w + 1] = v.y; Vs[r][w + 2] = v.z; Vs[r][w + 3] = v.w;
      }
    } else {
    for (int i = tid; i < BN * (DW / 4); i += NT) {
      int r = i / (DW / 4), w = (i % (DW / 4)) * 4, row = k0 + r;
      int4 v = row < L ? reinterpret_cast<const int4*>(K + (base + row) * DW)[w / 4] : make_int4(0, 0, 0, 0);
      Ks[r][w] = v.x; Ks[r][w + 1] = v.y; Ks[r][w + 2] = v.z; Ks[r][w + 3] = v.w;
    }
    if (GH) {
      for (int i = tid; i < BN * (HD / 8); i += NT) {
        int r = i / (HD / 8), h = i % (HD / 8), row = k0 + r;
        int4 v = row < L ? reinterpret_cast<const int4*>((const __half*)V + (base + row) * HD)[h] : make_int4(0, 0, 0, 0);
        int p[4] = {v.x, v.y, v.z, v.w};
        for (int b = 0; b < 4; b++) {
          if (SH) Vs[r][h * 4 + b] = p[b];
          else {
            __half2 x = *reinterpret_cast<__half2*>(&p[b]);
            reinterpret_cast<float*>(Vs[r])[h * 8 + b * 2] = __low2float(x);
            reinterpret_cast<float*>(Vs[r])[h * 8 + b * 2 + 1] = __high2float(x);
          }
        }
      }
    } else {
      for (int i = tid; i < BN * (HD / 4); i += NT) {
        int r = i / (HD / 4), h = i % (HD / 4), row = k0 + r;
        float4 v = row < L ? reinterpret_cast<const float4*>((const float*)V + (base + row) * HD)[h] : make_float4(0, 0, 0, 0);
        if (SH) {
          __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
          Vs[r][h * 2] = *reinterpret_cast<int*>(&a); Vs[r][h * 2 + 1] = *reinterpret_cast<int*>(&b);
        } else {
          float* d = reinterpret_cast<float*>(Vs[r]) + h * 4;
          d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
        }
      }
    }
    }
    __syncthreads();
    if (PRE) fetch(k0 + BN);
    {
      int acc[4][CPT];
      for (int i = 0; i < 4; i++) for (int j = 0; j < CPT; j++) acc[i][j] = 0;
      if (WL) {
#pragma unroll 2
        for (int w = 0; w < DW; w += 4) {
          int4 qa[4], kb[CPT];
          for (int i = 0; i < 4; i++) qa[i] = *reinterpret_cast<const int4*>(&Qs[sy + 16 * i][w]);
          for (int j = 0; j < CPT; j++) kb[j] = *reinterpret_cast<const int4*>(&Ks[sx * CPT + j][w]);
          for (int i = 0; i < 4; i++) for (int j = 0; j < CPT; j++) {
            acc[i][j] = __dp4a(qa[i].x, kb[j].x, acc[i][j]); acc[i][j] = __dp4a(qa[i].y, kb[j].y, acc[i][j]);
            acc[i][j] = __dp4a(qa[i].z, kb[j].z, acc[i][j]); acc[i][j] = __dp4a(qa[i].w, kb[j].w, acc[i][j]);
          }
        }
      } else {
#pragma unroll 8
      for (int w = 0; w < DW; w++) {
        int qa[4], kb[CPT];
        for (int i = 0; i < 4; i++) qa[i] = Qs[sy + 16 * i][w];
        for (int j = 0; j < CPT; j++) kb[j] = Ks[sx * CPT + j][w];
        for (int i = 0; i < 4; i++) for (int j = 0; j < CPT; j++) acc[i][j] = __dp4a(qa[i], kb[j], acc[i][j]);
      }
      }
      for (int j = 0; j < CPT; j++) {
        int c = sx * CPT + j, col = k0 + c;
        float ksc = col < L ? ks[base + col] : 0.f;
        for (int i = 0; i < 4; i++) Ss[sy + 16 * i][c] = col < L ? (float)acc[i][j] * qsc[i] * ksc : -INFINITY;
      }
    }
    __syncthreads();
    {   // running softmax, 2 threads per query
      int r = tid / 2, part = tid % 2;
      float mx = -INFINITY;
      for (int c = 0; c < KPT; c++) mx = fmaxf(mx, Ss[r][part * KPT + c]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      float m_old = m_s[r], m_new = fmaxf(m_old, mx), sum = 0.f;
      __syncwarp();
      for (int c = 0; c < KPT; c++) {
        float s = Ss[r][part * KPT + c], p = s == -INFINITY ? 0.f : __expf(s - m_new);
        Ss[r][part * KPT + c] = p; sum += p;
      }
      sum += __shfl_xor_sync(0xffffffff, sum, 1);
      if (part == 0) {
        float alpha = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
        a_s[r] = alpha; l_s[r] = l_s[r] * alpha + sum; m_s[r] = m_new;
      }
    }
    __syncthreads();
    for (int i = 0; i < 8; i++) { float a = a_s[ty * 8 + i]; for (int j = 0; j < 8; j++) o[i][j] *= a; }
    if (WL >= 2) {
      constexpr int PS = WL >= 2 ? WL : 1;        // keys per load
      for (int c0 = 0; c0 < BN; c0 += PS) {
        float pa[PS][8];
        for (int i = 0; i < 8; i++) {
          if (PS == 4) { float4 x = *reinterpret_cast<const float4*>(&Ss[ty * 8 + i][c0]); pa[0][i] = x.x; pa[1 % PS][i] = x.y; pa[2 % PS][i] = x.z; pa[3 % PS][i] = x.w; }
          else { float2 x = *reinterpret_cast<const float2*>(&Ss[ty * 8 + i][c0]); pa[0][i] = x.x; pa[1 % PS][i] = x.y; }
        }
        for (int u = 0; u < PS; u++) {
          float vb[8];
          for (int j = 0; j < 4; j++) {
            int w = Vs[c0 + u][tx + 16 * j]; __half2 h = *reinterpret_cast<__half2*>(&w);
            vb[2 * j] = __low2float(h); vb[2 * j + 1] = __high2float(h);
          }
          for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) o[i][j] += pa[u][i] * vb[j];
        }
      }
    } else {
#pragma unroll 4
    for (int c = 0; c < BN; c++) {
      float pa[8], vb[8];
      for (int i = 0; i < 8; i++) pa[i] = Ss[ty * 8 + i][c];
      for (int j = 0; j < (PAIR ? 4 : 8); j++) {
        if (PAIR) {
          int w = Vs[c][tx + 16 * j]; __half2 h = *reinterpret_cast<__half2*>(&w);
          vb[2 * j % 8] = __low2float(h); vb[(2 * j + 1) % 8] = __high2float(h);
        } else if (SH) vb[j] = __half2float(reinterpret_cast<const __half*>(Vs[c])[tx + 16 * j]);
        else vb[j] = reinterpret_cast<const float*>(Vs[c])[tx + 16 * j];
      }
      for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) o[i][j] += pa[i] * vb[j];
    }
    }
    __syncthreads();
  }
  for (int i = 0; i < 8; i++) {
    int r = ty * 8 + i, row = q0 + r;
    if (row >= L) continue;
    float inv = 1.f / l_s[r];
    for (int j = 0; j < 8; j++) {
      int d = PAIR ? 2 * (tx + 16 * (j / 2)) + j % 2 : tx + 16 * j;
      O[(base + row) * HD + d] = o[i][j] * inv;
    }
  }
}

// reads n float4 as fast as the card can, to learn its real memory speed
__global__ void read_all(const float4* __restrict__ x, long n, float* out) {
  float s = 0.f;
  for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
    float4 v = x[i]; s += v.x + v.y + v.z + v.w;
  }
  if (s == 123.456f) *out = s;   // never true in practice; keeps the reads from being optimised away
}

typedef void (*Kern)(const int*, const int*, const float*, const float*, const void*, float*, int, float);
struct Variant { const char* name; Kern fn; int BN; bool GH, SH; std::vector<float> ms; double err; int NT = 256; int round = 1; };

static double median(std::vector<float> v) {
  std::sort(v.begin(), v.end()); size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
template <class T> static T* upload(const std::vector<T>& h) {
  T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}

int main(int argc, char** argv) {
  int L = 4096, BH = 30, rounds = 25, only = 0; const char* json = nullptr;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--tokens")) L = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--heads")) BH = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--rounds")) rounds = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--round")) only = atoi(argv[i + 1]);      // that round's variants plus the original
    else if (!strcmp(argv[i], "--json")) json = argv[i + 1];
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
  }
  if (L < 64 || BH < 1 || rounds < 1) { fprintf(stderr, "bad sizes\n"); return 1; }
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));

  // synthetic inputs, same seed everywhere. Speed does not depend on the values; error does, so treat error here as a
  // sanity check between variants, not as image quality.
  const long N = (long)BH * L; const float sm = 1.f / sqrtf((float)HD);
  std::vector<float> q(N * HD), k(N * HD), v(N * HD);
  {
    std::mt19937 g(7); std::normal_distribution<float> nd;
    std::vector<float> off(HD); for (auto& x : off) x = nd(g);
    for (auto& x : q) x = 1.5f * nd(g);
    for (auto& x : k) x = nd(g);
    for (long i = 0; i < N * HD; i++) v[i] = off[i % HD] + nd(g);
  }
  auto squeeze = [&](const std::vector<float>& x, std::vector<int>& packed, std::vector<float>& s) {
    packed.resize(N * DW); s.resize(N); signed char* b = reinterpret_cast<signed char*>(packed.data());
    for (long r = 0; r < N; r++) {
      float m = 1e-8f; for (int d = 0; d < HD; d++) m = std::max(m, fabsf(x[r * HD + d]));
      for (int d = 0; d < HD; d++) b[r * HD + d] = (signed char)lrintf(x[r * HD + d] * 127.f / m);
      s[r] = m / 127.f;
    }
  };
  std::vector<int> qi, ki; std::vector<float> qs, ks; squeeze(q, qi, qs); squeeze(k, ki, ks);
  std::vector<__half> vh(N * HD); for (long i = 0; i < N * HD; i++) vh[i] = __float2half(v[i]);

  int *dQ = upload(qi), *dK = upload(ki); float *dqs = upload(qs), *dks = upload(ks), *dV = upload(v); __half* dVh = upload(vh);
  float* dO; CK(cudaMalloc(&dO, N * HD * sizeof(float)));

  // exact answer on the CPU, in double, for a spread of queries
  const int NS = 48; std::vector<long> pick(NS); std::vector<double> exact((size_t)NS * HD);
  for (int s = 0; s < NS; s++) {
    long h = s % BH, r = ((long)s * 977 + 13) % L; pick[s] = h * L + r;
    std::vector<double> sc(L); double mx = -1e300, sum = 0;
    for (int c = 0; c < L; c++) {
      double a = 0; for (int d = 0; d < HD; d++) a += (double)q[pick[s] * HD + d] * k[(h * L + c) * HD + d];
      sc[c] = a / sqrt((double)HD); mx = std::max(mx, sc[c]);
    }
    for (int c = 0; c < L; c++) { double w = exp(sc[c] - mx); sum += w; for (int d = 0; d < HD; d++) exact[s * HD + d] += w * v[(h * L + c) * HD + d]; }
    for (int d = 0; d < HD; d++) exact[s * HD + d] /= sum;
  }

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  double bw = 0;
  {
    long n = (512L << 20) / 16; float4* x; float* out; CK(cudaMalloc(&x, n * 16)); CK(cudaMalloc(&out, 4)); CK(cudaMemset(x, 0, n * 16));
    for (int i = 0; i < 8; i++) {
      CK(cudaEventRecord(e0)); read_all<<<p.multiProcessorCount * 16, 256>>>(x, n, out); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (i > 1) bw = std::max(bw, n * 16 / (ms * 1e6));
    }
    CK(cudaFree(x)); CK(cudaFree(out));
  }

  std::vector<Variant> vars = {
    {"original",        attn<32, false, false, 1>, 32, false, false, {}, 0},
    {"half_fetch",      attn<32, true,  false, 2>, 32, true,  false, {}, 0},   // fewer bytes, same crowd
    {"half_counter_3",  attn<32, false, true,  3>, 32, false, true,  {}, 0},   // same bytes, 3 blocks
    {"half_both_3",     attn<32, true,  true,  3>, 32, true,  true,  {}, 0},   // fewer bytes, 3 blocks
    {"tray16_2",        attn<16, false, false, 2>, 16, false, false, {}, 0},   // control: small tray, still 2 blocks
    {"tray16_3",        attn<16, false, false, 3>, 16, false, false, {}, 0},
    {"tray16_4",        attn<16, false, false, 4>, 16, false, false, {}, 0},
    {"tray16_3_half",   attn<16, true,  false, 3>, 16, true,  false, {}, 0},
    {"tray16_4_half",   attn<16, true,  false, 4>, 16, true,  false, {}, 0},
    {"wide",            attn_wide<32, false, false, false, 0, 2>, 32, false, false, {}, 0, 128, 2},   // fewer shared-memory loads only
    {"wide_fetch",      attn_wide<32, true,  false, false, 0, 2>, 32, true,  false, {}, 0, 128, 2},
    {"wide_half",       attn_wide<32, true,  true,  true,  0, 3>, 32, true,  true,  {}, 0, 128, 2},   // = pair_3blk
    // round 3: 16-bit values everywhere; only pair loads and the third block change
    {"single_2blk",     attn_wide<32, true,  true,  false, 32, 2>, 32, true,  true,  {}, 0, 128, 3},
    {"pair_2blk",       attn_wide<32, true,  true,  true,  32, 2>, 32, true,  true,  {}, 0, 128, 3},
    {"single_3blk",     attn_wide<32, true,  true,  false, 0,  3>, 32, true,  true,  {}, 0, 128, 3},
    {"pair_3blk",       attn_wide<32, true,  true,  true,  0,  3>, 32, true,  true,  {}, 0, 128, 3},
    {"small_pair_4blk", attn_wide<16, true,  true,  true,  0,  4>, 16, true,  true,  {}, 0, 128, 3},   // does a fourth block pay?
    {"256thr_pair_3blk",attn<32, true, true, 3, true>,             32, true,  true,  {}, 0, 256, 3},   // pair loads without big hands
    // round 4: fetch the next tray early
    {"best_so_far",     attn_wide<32, true, true, true, 0,  3>,       32, true, true, {}, 0, 128, 4},
    {"pre_2blk",        attn_wide<32, true, true, true, 32, 2, true>, 32, true, true, {}, 0, 128, 4},
    {"pre_3blk",        attn_wide<32, true, true, true, 0,  3, true>, 32, true, true, {}, 0, 128, 4},
    {"pre_small_4blk",  attn_wide<16, true, true, true, 0,  4, true>, 16, true, true, {}, 0, 128, 4},
    // round 5: wider shared-memory loads, on top of the early fetch
    {"early_fetch",     attn_wide<32, true, true, true, 0, 3, true, 0>, 32, true, true, {}, 0, 128, 5},   // = pre_3blk
    {"wide_score",      attn_wide<32, true, true, true, 0, 3, true, 1>, 32, true, true, {}, 0, 128, 5},
    {"wide_score+w2",   attn_wide<32, true, true, true, 0, 3, true, 2>, 32, true, true, {}, 0, 128, 5},
    {"wide_score+w4",   attn_wide<32, true, true, true, 0, 3, true, 4>, 32, true, true, {}, 0, 128, 5},
  };
  if (only) vars.erase(std::remove_if(vars.begin() + 1, vars.end(), [&](const Variant& a) { return a.round != only; }), vars.end());
  dim3 grid((L + BM - 1) / BM, BH);
  auto run = [&](Variant& a) {
    CK(cudaEventRecord(e0));
    a.fn<<<grid, a.NT>>>(dQ, dK, dqs, dks, a.GH ? (const void*)dVh : (const void*)dV, dO, L, sm);
    CK(cudaGetLastError()); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms;
  };
  std::vector<float> o(N * HD);
  for (auto& a : vars) {      // correctness first, which also warms the card up
    CK(cudaMemset(dO, 0, N * HD * sizeof(float))); run(a);
    CK(cudaMemcpy(o.data(), dO, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (int s = 0; s < NS; s++) for (int d = 0; d < HD; d++) { double t = exact[s * HD + d], x = o[pick[s] * HD + d]; num += (x - t) * (x - t); den += t * t; }
    a.err = 100 * sqrt(num / den);
    if (!(a.err < 5)) { fprintf(stderr, "%s gives a wrong answer (%.2f%% error), stopping\n", a.name, a.err); return 1; }
  }
  // every round runs every variant, starting at a different one, so heat and clocks hit them all equally
  for (int r = 0; r < rounds; r++) for (size_t i = 0; i < vars.size(); i++) { Variant& a = vars[(i + r) % vars.size()]; a.ms.push_back(run(a)); }

  double t0 = median(vars[0].ms);
  printf("\n%s | %d SMs | %.0f GB/s measured | %d heads x %d tokens | %d rounds\n", p.name, p.multiProcessorCount, bw, BH, L, rounds);
  printf("%-22s %8s %7s %6s %5s %7s %8s %7s\n", "variant", "ms", "speed", "KB", "regs", "blk/SM", "mem ms", "error");
  FILE* f = json ? fopen(json, "w") : nullptr;
  if (json && !f) { fprintf(stderr, "cannot write %s\n", json); return 1; }
  if (f) fprintf(f, "{\"gpu\":\"%s\",\"sms\":%d,\"read_gbps\":%.1f,\"heads\":%d,\"tokens\":%d,\"rounds\":%d,\"variants\":[", p.name, p.multiProcessorCount, bw, BH, L, rounds);
  for (size_t i = 0; i < vars.size(); i++) {
    Variant& a = vars[i]; cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, a.fn));
    // blocks that can sit on one SM at once: 96 KB of shared memory and 64k registers on GP102/GP104
    int blk = std::min(98304 / std::max(1, (int)at.sharedSizeBytes), 65536 / (std::max(1, at.numRegs) * a.NT));
    double bytes = (double)grid.x * BH * L * (HD + 4 + HD * (a.GH ? 2 : 4));       // keys, key scales and values
    double mem = bytes / (bw * 1e6), t = median(a.ms), lo = *std::min_element(a.ms.begin(), a.ms.end()), hi = *std::max_element(a.ms.begin(), a.ms.end());
    printf("%-22s %8.2f %6.2fx %6.1f %5d %7d %8.1f %6.2f%%\n", a.name, t, t0 / t, at.sharedSizeBytes / 1024., at.numRegs, blk, mem, a.err);
    if (f) fprintf(f, "%s{\"name\":\"%s\",\"ms\":%.3f,\"min\":%.3f,\"max\":%.3f,\"shared_bytes\":%zu,\"regs\":%d,\"blocks_per_sm\":%d,\"mem_floor_ms\":%.2f,\"error_pct\":%.4f}",
                   i ? "," : "", a.name, t, lo, hi, at.sharedSizeBytes, at.numRegs, blk, mem, a.err);
  }
  if (f) { fprintf(f, "]}\n"); fclose(f); }
  printf("mem ms = time the memory fetches alone would take at the measured speed\n");
  return 0;
}
