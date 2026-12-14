// The kernels of the Metal device.
//
// Each kernel matches the CPU reference (nim-compute's `cpu/backend.nim` and
// `cpu/nn.nim`): the same formula, the same NaN rule, the same order of a
// sum. Every thread computes one output (an element, a line, a row) from a
// loop in index order, so one input gives one set of bits; no atomics.
//
// A float32 operation computes in float32 here and on the CPU alike
// (nim-compute's CT-1). The library is compiled with
// MTLMathModeSafe, the functions are the `precise` ones (CT-4), and no
// a*b + c is fused into one rounding (the pragma below, CT-7): safe mode
// alone fuses inside a statement, which an M2 showed on 2026-11-11.
//
// Buffers are bound at offset 0; a view's offset and strides, in elements,
// travel in its `Desc`.

#include <metal_stdlib>
using namespace metal;

// The simdgroup matrix products of k_gemm keep their own multiply-add; this
// governs the arithmetic written out below.
#pragma METAL fp contract(off)

#define MAX_RANK 6

struct Desc {
  int rank;
  int offset;
  int dims[MAX_RANK];
  int strides[MAX_RANK];
};

// The element offset of linear index `i`, counted row-major over `d.dims`.
inline int offsetOf(constant Desc& d, uint i) {
  int off = d.offset;
  uint r = i;
  for (int k = d.rank - 1; k >= 0; --k) {
    uint dim = uint(d.dims[k]);
    off += int(r % dim) * d.strides[k];
    r /= dim;
  }
  return off;
}

// --- dtypes ---------------------------------------------------------------

// The codes the host passes (backend.nim's `dtypeCode`).
#define DT_F32 0
#define DT_F16 1
#define DT_BF16 2
#define DT_I8 3
#define DT_I16 4
#define DT_I32 5
#define DT_U8 6
#define DT_U16 7
#define DT_U32 8
#define DT_BOOL 9

inline float bf16ToFloat(ushort b) { return as_type<float>(uint(b) << 16); }

// llm_quantize's bf16FromFloat32: nearest even, a NaN stays a quiet NaN.
inline ushort bf16FromFloat(float f) {
  uint x = as_type<uint>(f);
  if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u)
    return ushort(x >> 16) | ushort(0x0040);
  return ushort((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}

// llm_quantize's halfFromFloat32, bit for bit.
inline ushort halfFromFloat(float f) {
  uint x = as_type<uint>(f);
  ushort sign = ushort((x >> 16) & 0x8000u);
  int e8 = int((x >> 23) & 0xFFu);
  uint mant = x & 0x7FFFFFu;
  if (e8 == 0xFF) return sign | ushort(0x7C00) | (mant != 0u ? ushort(0x200) : ushort(0));
  int e = e8 - 127 + 15;
  if (e >= 0x1F) return sign | ushort(0x7C00);
  if (e <= 0) {
    if (e < -10) return sign;
    uint m = mant | 0x800000u;
    uint shift = uint(14 - e);
    uint r = m >> shift;
    uint rem = m & ((1u << shift) - 1u);
    uint half_ = 1u << (shift - 1u);
    if (rem > half_ || (rem == half_ && (r & 1u) == 1u)) r += 1u;
    return sign | ushort(r);
  }
  uint r = (uint(e) << 10) | (mant >> 13);
  uint rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) == 1u)) r += 1u;
  return sign | ushort(r);
}

inline bool isIntCode(int c) { return c >= DT_I8; }

inline float loadFloat(device const uchar* p, int code, int i) {
  switch (code) {
    case DT_F32: return ((device const float*)p)[i];
    case DT_F16: return float(as_type<half>(((device const ushort*)p)[i]));
    case DT_BF16: return bf16ToFloat(((device const ushort*)p)[i]);
    case DT_I8: return float(((device const char*)p)[i]);
    case DT_I16: return float(((device const short*)p)[i]);
    case DT_I32: return float(((device const int*)p)[i]);
    case DT_U8: return float(p[i]);
    case DT_U16: return float(((device const ushort*)p)[i]);
    case DT_U32: return float(((device const uint*)p)[i]);
    default: return p[i] != 0 ? 1.0f : 0.0f;
  }
}

inline long loadLong(device const uchar* p, int code, int i) {
  switch (code) {
    case DT_I8: return long(((device const char*)p)[i]);
    case DT_I16: return long(((device const short*)p)[i]);
    case DT_I32: return long(((device const int*)p)[i]);
    case DT_U8: return long(p[i]);
    case DT_U16: return long(((device const ushort*)p)[i]);
    case DT_U32: return long(((device const uint*)p)[i]);
    default: return p[i] != 0 ? 1 : 0;
  }
}

// Toward zero, saturating at [lo, hi]; NaN is 0. The bounds are compared in
// float: hi = 2^n - 1 rounds up to 2^n, and no float lies between the two,
// so the comparison agrees with the CPU's float64 one.
inline long floatToLong(float x, long lo, long hi) {
  if (x != x) return 0;
  float t = trunc(x);
  if (t <= float(lo)) return lo;
  if (t >= float(hi)) return hi;
  return long(t);
}

inline void intRange(int code, thread long& lo, thread long& hi) {
  switch (code) {
    case DT_I8: lo = -128; hi = 127; break;
    case DT_I16: lo = -32768; hi = 32767; break;
    case DT_I32: lo = -2147483648L; hi = 2147483647L; break;
    case DT_U8: lo = 0; hi = 255; break;
    case DT_U16: lo = 0; hi = 65535; break;
    default: lo = 0; hi = 4294967295L; break;
  }
}

inline void storeLong(device uchar* p, int code, int i, long v) {
  switch (code) {
    case DT_I8: ((device char*)p)[i] = char(v); break;
    case DT_I16: ((device short*)p)[i] = short(v); break;
    case DT_I32: ((device int*)p)[i] = int(v); break;
    case DT_U8: p[i] = uchar(v); break;
    case DT_U16: ((device ushort*)p)[i] = ushort(v); break;
    case DT_U32: ((device uint*)p)[i] = uint(v); break;
    default: break;
  }
}

inline void storeFloat(device uchar* p, int code, int i, float x) {
  switch (code) {
    case DT_F32: ((device float*)p)[i] = x; break;
    case DT_F16: ((device ushort*)p)[i] = halfFromFloat(x); break;
    case DT_BF16: ((device ushort*)p)[i] = bf16FromFloat(x); break;
    case DT_BOOL: p[i] = x != 0.0f ? 1 : 0; break;
    default: {
      long lo, hi;
      intRange(code, lo, hi);
      storeLong(p, code, i, floatToLong(x, lo, hi));
    }
  }
}

// --- the record of dropped NaN ------------

// nim-compute's NanDrop ordinal of a cast (the generated kernels get theirs from the host): the
// word of the device's record (`nanFlags`) that an
// operation sets to 1 when it drops a NaN of its input. Only 1 is ever written, never read
// and changed, so the record is the same in whatever order the threads write it (ND-4).
#define ND_CAST 7

// A float element `v` stored into dtype `code`: a NaN cast to an integer or bool is dropped.
inline void noteCast(device uint* drops, float v, int code) {
  if (v != v && code >= DT_I8) drops[ND_CAST] = 1u;
}

// --- copy and fill --------------------------------------------------------

struct ConvertParams { int srcCode; int dstCode; };

// dst = src, converting the dtype as the CPU does through float64: a float
// source is exact in float32, an integer source of at most 32 bits is
// carried in a long.
kernel void k_convert(device const uchar* src [[buffer(0)]],
                      device uchar* dst [[buffer(1)]],
                      device uint* drops [[buffer(2)]],
                      constant Desc& s [[buffer(3)]],
                      constant Desc& d [[buffer(4)]],
                      constant ConvertParams& p [[buffer(5)]],
                      uint gid [[thread_position_in_grid]]) {
  int so = offsetOf(s, gid);
  int dO = offsetOf(d, gid);
  if (isIntCode(p.srcCode)) {
    long v = loadLong(src, p.srcCode, so);
    if (p.dstCode == DT_BOOL) dst[dO] = v != 0 ? 1 : 0;
    else if (isIntCode(p.dstCode)) {
      long lo, hi;
      intRange(p.dstCode, lo, hi);
      storeLong(dst, p.dstCode, dO, clamp(v, lo, hi));
    } else storeFloat(dst, p.dstCode, dO, float(v));
  } else {
    const float v = loadFloat(src, p.srcCode, so);
    noteCast(drops, v, p.dstCode);
    storeFloat(dst, p.dstCode, dO, v);
  }
}

struct BitsParams { int size; uint lo; uint hi; };

// Same dtype: the element's bytes, unchanged (NaN payloads included).
kernel void k_copy_bits(device const uchar* src [[buffer(0)]],
                        device uchar* dst [[buffer(1)]],
                        constant Desc& s [[buffer(2)]],
                        constant Desc& d [[buffer(3)]],
                        constant BitsParams& p [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
  int so = offsetOf(s, gid);
  int dO = offsetOf(d, gid);
  switch (p.size) {
    case 1: dst[dO] = src[so]; break;
    case 2: ((device ushort*)dst)[dO] = ((device const ushort*)src)[so]; break;
    case 4: ((device uint*)dst)[dO] = ((device const uint*)src)[so]; break;
    default: ((device ulong*)dst)[dO] = ((device const ulong*)src)[so]; break;
  }
}

// Every element of `d` set to the bit pattern (lo, hi) of `size` bytes,
// which the host encoded with the CPU's conversion.
kernel void k_fill(device uchar* dst [[buffer(0)]],
                   constant Desc& d [[buffer(1)]],
                   constant BitsParams& p [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  int dO = offsetOf(d, gid);
  switch (p.size) {
    case 1: dst[dO] = uchar(p.lo); break;
    case 2: ((device ushort*)dst)[dO] = ushort(p.lo); break;
    case 4: ((device uint*)dst)[dO] = p.lo; break;
    default: ((device ulong*)dst)[dO] = (ulong(p.hi) << 32) | ulong(p.lo); break;
  }
}

// A buffer taken from the reuse pool, zeroed in queue order.
kernel void k_zero(device uint* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  dst[gid] = 0u;
}

// --- elementwise ----------------------------------------------------------

// Nim's max (system/comparisons.nim, Nim 2.2): `if y <= x or y != y: x else: y`, which the
// CPU reference's L2 floor and cross-entropy max compute: the operand that is not NaN, and
// the first operand on a tie (max(-0, 0) is -0).
inline float nimMax(float x, float y) { return (y <= x || y != y) ? x : y; }

// k_binary, k_unary and k_unary_backward: nim-kernel-gen generates them whole from nim-compute's
// Nim formulas (`gpu_kernels`), with their own `kg_Layout` (the bytes of `Desc`) and `kg_at`,
// and the backend puts them here when it loads this file (`withElementwiseKernels`). The word of the NaN record they set comes from the host.
// nim-kernel-gen: elementwiseKernels

// --- along one axis -------------------------------------------------------

struct AxisParams { int op; int n; int xStep; int yStep; };

// One thread per output element. `dx` has the output's dims and the input's
// strides, so it points at the first element of the line being reduced.
kernel void k_reduce(device const float* x [[buffer(0)]],
                     device float* y [[buffer(1)]],
                     constant Desc& dx [[buffer(2)]],
                     constant Desc& dy [[buffer(3)]],
                     constant AxisParams& p [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
  int xo = offsetOf(dx, gid);
  float r;
  if (p.op == 2) {
    float acc = x[xo];
    for (int i = 1; i < p.n; ++i) {
      float v = x[xo + i * p.xStep];
      if (acc != acc) break;
      if (v != v || v > acc) acc = v;
    }
    r = acc;
  } else {
    float total = 0.0f;
    for (int i = 0; i < p.n; ++i) total += x[xo + i * p.xStep];
    r = p.op == 1 ? total / float(p.n) : total;
  }
  y[offsetOf(dy, gid)] = r;
}

// One thread per line: the max by `>` from the first element, exp(x - max),
// their sum in index order, then the division.
kernel void k_softmax(device const float* x [[buffer(0)]],
                      device float* y [[buffer(1)]],
                      constant Desc& dx [[buffer(2)]],
                      constant Desc& dy [[buffer(3)]],
                      constant AxisParams& p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
  int xo = offsetOf(dx, gid);
  int yo = offsetOf(dy, gid);
  float m = x[xo];
  for (int i = 1; i < p.n; ++i) {
    float v = x[xo + i * p.xStep];
    if (v > m) m = v;
  }
  float total = 0.0f;
  for (int i = 0; i < p.n; ++i) {
    float e = precise::exp(x[xo + i * p.xStep] - m);
    y[yo + i * p.yStep] = e;
    total += e;
  }
  for (int i = 0; i < p.n; ++i) y[yo + i * p.yStep] = y[yo + i * p.yStep] / total;
}

// --- matrix product -------------------------------------------------------

// Operands as (batch, rows, cols) with their strides; a batch stride of 0
// repeats one matrix. `a` and `b` may be float16 or bfloat16 under a float32
// `c`.
struct GemmParams {
  int m; int n; int k;
  int transA; int transB; int accumulate;
  int aCode; int bCode;
  int aBatch; int aRow; int aCol;
  int bBatch; int bRow; int bCol;
  int cBatch; int cRow;
  int aOffset; int bOffset; int cOffset;
};

// A threadgroup computes a GEMM_BM x GEMM_BN tile of `c` with 4 simdgroups,
// each a 32 x 32 block of 8 x 8 matrices. The k axis is walked in steps of
// GEMM_BK through threadgroup memory, where the operands arrive as float
// whatever their dtype, stride or transpose, zero beyond the edges. Every
// element of `c` is summed in the same order on every run: the k steps in
// order, and inside a step the hardware's fixed order of the 8 x 8 products.
// An accumulating product adds the sum to `c` once, at the end.
// Every loop over the 8 x 8 blocks is unrolled, so that the blocks stay in
// registers; `#pragma unroll` alone left them in memory (a 20-fold slowdown
// measured on an M2, 2026-10-30).
#define UNROLL _Pragma("clang loop unroll(full)")
#define GEMM_BM 64
#define GEMM_BN 64
#define GEMM_BK 16
#define GEMM_THREADS 128

// The element of an operand of dtype code C, as float; C is a template
// argument, so each instantiation reads one dtype without a branch.
template <int C> inline float loadAs(device const uchar* p, int i) {
  if (C == DT_F16) return float(as_type<half>(((device const ushort*)p)[i]));
  if (C == DT_BF16) return bf16ToFloat(((device const ushort*)p)[i]);
  return ((device const float*)p)[i];
}

template <int AC, int BC>
kernel void k_gemm(device const uchar* a [[buffer(0)]],
                   device const uchar* b [[buffer(1)]],
                   device float* c [[buffer(2)]],
                   constant GemmParams& p [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float As[GEMM_BM * GEMM_BK];   // [i][l], or [l][i]
  threadgroup float Bs[GEMM_BK * GEMM_BN];   // [l][j], or [j][l]
  threadgroup float edge[4 * 64];            // one 8 x 8 block per simdgroup
  const int bi = int(tg.z);
  const int i0 = int(tg.y) * GEMM_BM;
  const int j0 = int(tg.x) * GEMM_BN;
  // The logical strides of op(a) (i, l) and op(b) (l, j).
  const int sAi = p.transA ? p.aCol : p.aRow;
  const int sAl = p.transA ? p.aRow : p.aCol;
  const int sBl = p.transB ? p.bCol : p.bRow;
  const int sBj = p.transB ? p.bRow : p.bCol;
  const int ab = p.aOffset + bi * p.aBatch;
  const int bb = p.bOffset + bi * p.bBatch;
  const bool aRowMajor = sAl == 1;
  const bool bRowMajor = sBj == 1;
  const int sgRow = int(sg / 2) * 32;
  const int sgCol = int(sg % 2) * 32;
  simdgroup_float8x8 acc[4][4];
  UNROLL
  for (int r = 0; r < 4; ++r)
    UNROLL
    for (int q = 0; q < 4; ++q) acc[r][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int l0 = 0; l0 < p.k; l0 += GEMM_BK) {
    // Neighbouring threads read neighbouring addresses along whichever axis
    // has stride 1, and write neighbouring words of the tile: a tile is held
    // as [i][l] / [l][j] when that axis is the inner one, transposed
    // otherwise, and `simdgroup_load` transposes it back.
    for (int e = int(tid); e < GEMM_BM * GEMM_BK; e += GEMM_THREADS) {
      int ii, ll;
      if (aRowMajor) { ii = e / GEMM_BK; ll = e % GEMM_BK; }
      else { ll = e / GEMM_BM; ii = e % GEMM_BM; }
      const int gi = i0 + ii, gl = l0 + ll;
      As[e] = (gi < p.m && gl < p.k) ? loadAs<AC>(a, ab + gi * sAi + gl * sAl) : 0.0f;
    }
    for (int e = int(tid); e < GEMM_BK * GEMM_BN; e += GEMM_THREADS) {
      int ll, jj;
      if (bRowMajor) { ll = e / GEMM_BN; jj = e % GEMM_BN; }
      else { jj = e / GEMM_BK; ll = e % GEMM_BK; }
      const int gl = l0 + ll, gj = j0 + jj;
      Bs[e] = (gl < p.k && gj < p.n) ? loadAs<BC>(b, bb + gl * sBl + gj * sBj) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int kk = 0; kk < GEMM_BK; kk += 8) {
      simdgroup_float8x8 af[4], bf[4];
      UNROLL
      for (int r = 0; r < 4; ++r) {
        const int row = sgRow + r * 8;
        if (aRowMajor) simdgroup_load(af[r], As + row * GEMM_BK + kk, GEMM_BK);
        else simdgroup_load(af[r], As + kk * GEMM_BM + row, GEMM_BM, ulong2(0, 0), true);
      }
      UNROLL
      for (int q = 0; q < 4; ++q) {
        const int col = sgCol + q * 8;
        if (bRowMajor) simdgroup_load(bf[q], Bs + kk * GEMM_BN + col, GEMM_BN);
        else simdgroup_load(bf[q], Bs + col * GEMM_BK + kk, GEMM_BK, ulong2(0, 0), true);
      }
      UNROLL
      for (int r = 0; r < 4; ++r)
        UNROLL
        for (int q = 0; q < 4; ++q) simdgroup_multiply_accumulate(acc[r][q], af[r], bf[q], acc[r][q]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // A block wholly inside `c` is stored straight to it unless it accumulates;
  // otherwise it goes through `edge` and each lane writes two elements.
  const int cBase = p.cOffset + bi * p.cBatch;
  UNROLL
  for (int r = 0; r < 4; ++r) {
    UNROLL
    for (int q = 0; q < 4; ++q) {
      const int bi0 = i0 + sgRow + r * 8, bj0 = j0 + sgCol + q * 8;
      if (!p.accumulate && bi0 + 8 <= p.m && bj0 + 8 <= p.n) {
        simdgroup_store(acc[r][q], c + cBase + bi0 * p.cRow + bj0, ulong(p.cRow));
      } else {
        threadgroup float* mine = edge + sg * 64;
        simdgroup_store(acc[r][q], mine, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
          const int gi = bi0 + e / 8, gj = bj0 + e % 8;
          if (gi < p.m && gj < p.n) {
            const int co = cBase + gi * p.cRow + gj;
            c[co] = p.accumulate ? c[co] + mine[e] : mine[e];
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

#define GEMM_INSTANCE(AC, BC) \
  template [[host_name("k_gemm_" #AC "_" #BC)]] kernel void k_gemm<AC, BC>( \
    device const uchar*, device const uchar*, device float*, constant GemmParams&, uint3, uint, uint, uint);
GEMM_INSTANCE(0, 0)
GEMM_INSTANCE(0, 1)
GEMM_INSTANCE(0, 2)
GEMM_INSTANCE(1, 0)
GEMM_INSTANCE(1, 1)
GEMM_INSTANCE(1, 2)
GEMM_INSTANCE(2, 0)
GEMM_INSTANCE(2, 1)
GEMM_INSTANCE(2, 2)

// --- fused transformer operations (contiguous views) ----------------------

struct RowParams { int rows; int n; int hasWeight; float eps; int xOff; int yOff; int wOff; int gOff; int sOff; };

// The sum of squares with Kahan's compensation, in float32 (CT-5 lets each device choose its order; the CPU adds in index order).
inline float rowScale(device const float* x, int base, int n, float eps) {
  float sum = 0.0f, comp = 0.0f;
  for (int j = 0; j < n; ++j) {
    float v = x[base + j];
    float term = v * v - comp;
    float t = sum + term;
    comp = (t - sum) - term;
    sum = t;
  }
  return 1.0f / precise::sqrt(sum / float(n) + eps);
}

kernel void k_rms_norm(device const float* x [[buffer(0)]],
                       device float* y [[buffer(1)]],
                       device const float* w [[buffer(2)]],
                       constant RowParams& p [[buffer(3)]],
                       uint r [[thread_position_in_grid]]) {
  int base = int(r) * p.n;
  float s = rowScale(x, p.xOff + base, p.n, p.eps);
  for (int j = 0; j < p.n; ++j) {
    float scaled = x[p.xOff + base + j] * s;
    y[p.yOff + base + j] = p.hasWeight ? scaled * w[p.wOff + j] : scaled;
  }
}

// Each row's scale, for the weight's gradient (one thread per row).
kernel void k_rms_scale(device const float* x [[buffer(0)]],
                        device float* scale [[buffer(1)]],
                        constant RowParams& p [[buffer(2)]],
                        uint r [[thread_position_in_grid]]) {
  scale[p.sOff + int(r)] = rowScale(x, p.xOff + int(r) * p.n, p.n, p.eps);
}

// dx_k = s g_k w_k - (s^3 / n) x_k sum_j(g_j w_j x_j), one thread per row.
kernel void k_rms_norm_dx(device const float* x [[buffer(0)]],
                          device const float* g [[buffer(1)]],
                          device const float* w [[buffer(2)]],
                          device float* dx [[buffer(3)]],
                          constant RowParams& p [[buffer(4)]],
                          uint r [[thread_position_in_grid]]) {
  int base = int(r) * p.n;
  float s = rowScale(x, p.xOff + base, p.n, p.eps);
  float dot = 0.0f, comp = 0.0f;
  for (int j = 0; j < p.n; ++j) {
    float wj = p.hasWeight ? w[p.wOff + j] : 1.0f;
    float term = g[p.gOff + base + j] * wj * x[p.xOff + base + j] - comp;
    float t = dot + term;
    comp = (t - dot) - term;
    dot = t;
  }
  float coef = s * s * s / float(p.n) * dot;
  for (int j = 0; j < p.n; ++j) {
    float wj = p.hasWeight ? w[p.wOff + j] : 1.0f;
    dx[p.yOff + base + j] = s * g[p.gOff + base + j] * wj - coef * x[p.xOff + base + j];
  }
}

// dw_j = sum over rows of g_j x_j s, one thread per column, rows in order.
kernel void k_rms_norm_dw(device const float* x [[buffer(0)]],
                          device const float* g [[buffer(1)]],
                          device const float* scale [[buffer(2)]],
                          device float* dw [[buffer(3)]],
                          constant RowParams& p [[buffer(4)]],
                          uint j [[thread_position_in_grid]]) {
  float sum = 0.0f, comp = 0.0f;
  for (int r = 0; r < p.rows; ++r) {
    int at = r * p.n + int(j);
    float term = g[p.gOff + at] * x[p.xOff + at] * scale[p.sOff + r] - comp;
    float t = sum + term;
    comp = (t - sum) - term;
    sum = t;
  }
  dw[p.yOff + int(j)] = sum;
}

struct RopeParams { int d; int positions; int inverse; int adjacent; int xOff; int cOff; int sOff; int yOff; };

// One thread per pair: lane l = gid / (d/2), pair i = gid % (d/2).
kernel void k_rope(device const float* x [[buffer(0)]],
                   device const float* cosT [[buffer(1)]],
                   device const float* sinT [[buffer(2)]],
                   device float* y [[buffer(3)]],
                   constant RopeParams& p [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
  int half_ = p.d / 2;
  int l = int(gid) / half_;
  int i = int(gid) % half_;
  int pos = l % p.positions;
  float c = cosT[p.cOff + pos * half_ + i];
  float s = (p.inverse ? -1.0f : 1.0f) * sinT[p.sOff + pos * half_ + i];
  int ia = p.adjacent ? 2 * i : i;
  int ib = p.adjacent ? 2 * i + 1 : half_ + i;
  float a = x[p.xOff + l * p.d + ia];
  float b = x[p.xOff + l * p.d + ib];
  y[p.yOff + l * p.d + ia] = a * c - b * s;
  y[p.yOff + l * p.d + ib] = b * c + a * s;
}

struct MaskParams { int rows; int cols; int queryLength; int offset; int window; float fill; int zeroMasked; int xOff; int yOff; };

kernel void k_causal_mask(device const float* x [[buffer(0)]],
                          device float* y [[buffer(1)]],
                          constant MaskParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
  int c = int(gid % uint(p.cols));
  int r = int((gid / uint(p.cols)) % uint(p.rows));
  int q = (r % p.queryLength) + p.offset;
  bool masked = c > q || (p.window > 0 && c <= q - p.window);
  y[p.yOff + int(gid)] = masked ? (p.zeroMasked ? 0.0f : p.fill) : x[p.xOff + int(gid)];
}

// --- the chunked cross-entropy --------------------------------------------

struct LossParams {
  int n; int count; int k; int first;
  float softcap; float gradScale;
  int sOff; int tOff; int pOff; int rOff; int dOff;
};

inline float cappedScore(float s, float softcap) {
  return softcap == 0.0f ? s : softcap * precise::tanh(s / softcap);
}

// One thread per row: the chunk's max, then the sum of exp against the new
// max, then the target term, all in index order.
kernel void k_ce_chunk(device const float* scores [[buffer(0)]],
                       device const int* targets [[buffer(1)]],
                       device const float* probs [[buffer(2)]],
                       device float* state [[buffer(3)]],
                       constant LossParams& p [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
  device const float* row = scores + p.sOff + int(i) * p.count;
  device float* st = state + p.rOff + int(i) * 3;
  float m = st[0];
  for (int j = 0; j < p.count; ++j) m = nimMax(m, cappedScore(row[j], p.softcap));
  float s = st[1] * precise::exp(st[0] - m);
  for (int j = 0; j < p.count; ++j) s += precise::exp(cappedScore(row[j], p.softcap) - m);
  st[0] = m;
  st[1] = s;
  for (int j = 0; j < p.k; ++j) {
    int t = targets[p.tOff + int(i) * p.k + j];
    if (t >= p.first && t < p.first + p.count)
      st[2] += probs[p.pOff + int(i) * p.k + j] * cappedScore(row[t - p.first], p.softcap);
  }
}

// One thread per score.
kernel void k_ce_chunk_backward(device const float* scores [[buffer(0)]],
                                device const int* targets [[buffer(1)]],
                                device const float* probs [[buffer(2)]],
                                device const float* lse [[buffer(3)]],
                                device float* d [[buffer(4)]],
                                constant LossParams& p [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
  int i = int(gid) / p.count;
  int j = int(gid) % p.count;
  device const int* tg = targets + p.tOff + i * p.k;
  device const float* pr = probs + p.pOff + i * p.k;
  float out;
  if (tg[0] < 0) {
    out = 0.0f;
  } else {
    float s = scores[p.sOff + int(gid)];
    float l = lse[p.rOff + i];
    if (p.softcap == 0.0f) {
      out = precise::exp(s - l) * p.gradScale;
      for (int m = 0; m < p.k; ++m)
        if (tg[m] == p.first + j) out = out - pr[m] * p.gradScale;
    } else {
      float th = precise::tanh(s / p.softcap);
      float g = precise::exp(p.softcap * th - l);
      for (int m = 0; m < p.k; ++m)
        if (tg[m] == p.first + j) g -= pr[m];
      out = g * p.gradScale * (1.0f - th * th);
    }
  }
  d[p.dOff + int(gid)] = out;
}

// --- the gated delta rule -------------------------------------------------

// The columns of a head's state (dk x dv) evolve independently, so a
// threadgroup takes one head and 32 of its columns (grid: column groups x
// heads). Its DELTA_SG simdgroups own the rows (key channel i = sg +
// DELTA_SG * r) and its lanes the columns (j = 32 * group + lane): each thread
// keeps R entries of the state in registers. A sum over i (one per column)
// goes through threadgroup memory and is added in simdgroup order; a sum over
// j (one per row) is a `simd_sum` inside the group, and the backward pass
// adds the groups' sums in group order in `k_delta_reduce`. Every order is
// fixed, so one input gives one set of bits. The arithmetic is float32.
#define DELTA_SG 16
#define DELTA_BLOCK 16   // nim-compute's deltaCheckpointEvery

struct DeltaParams {
  int t; int h; int dk; int dv; int gw;
  int reads; int keep; int final_;
  int qOff; int kOff; int vOff; int gOff; int bOff; int oOff; int cOff; int fOff;
};

// Every thread gets its column's sum of `part` over the rows of all simdgroups.
inline float columnSum(float part, threadgroup float* red, uint sg, uint lane) {
  red[sg * 32 + lane] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = 0.0f;
  for (int s = 0; s < DELTA_SG; ++s) acc += red[s * 32 + lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return acc;
}

// The decay and the key of the thread's rows at token row `base`.
template <int R>
inline void rowValues(device const float* g, int gOff, int gw, device const float* k, int kOff, int dk,
                      int base, uint sg, thread float* a, thread float* kk) {
  UNROLL
  for (int r = 0; r < R; ++r) {
    const int i = int(sg) + DELTA_SG * r;
    const bool in = i < dk;
    a[r] = in ? precise::exp(g[gOff + base * gw + (gw == 1 ? 0 : i)]) : 0.0f;
    kk[r] = in ? k[kOff + base * dk + i] : 0.0f;
  }
}

// One token of the rule on the thread's entries, in the CPU reference's
// order: u = sum_i S_ij (a_i k_i), d = beta (v - u), S = S a + k d^T.
template <int R>
inline void deltaStep(thread float (&s)[R], thread float* a, thread float* kk, float v, float beta,
                      threadgroup float* red, uint sg, uint lane) {
  float part = 0.0f;
  UNROLL
  for (int r = 0; r < R; ++r) part += s[r] * (a[r] * kk[r]);
  const float d = beta * (v - columnSum(part, red, sg, lane));
  UNROLL
  for (int r = 0; r < R; ++r) s[r] = s[r] * a[r] + kk[r] * d;
}

template <int R>
inline void storeColumn(thread float (&s)[R], device float* dst, int dk, int dv, int j, uint sg) {
  UNROLL
  for (int r = 0; r < R; ++r) {
    const int i = int(sg) + DELTA_SG * r;
    if (i < dk && j < dv) dst[i * dv + j] = s[r];
  }
}

template <int R>
inline void loadColumn(thread float (&s)[R], device const float* src, int dk, int dv, int j, uint sg) {
  UNROLL
  for (int r = 0; r < R; ++r) {
    const int i = int(sg) + DELTA_SG * r;
    s[r] = (i < dk && j < dv) ? src[i * dv + j] : 0.0f;
  }
}

template <int R>
kernel void k_delta_forward(device const float* q [[buffer(0)]],
                            device const float* k [[buffer(1)]],
                            device const float* v [[buffer(2)]],
                            device const float* g [[buffer(3)]],
                            device const float* beta [[buffer(4)]],
                            device float* o [[buffer(5)]],
                            device float* ck [[buffer(6)]],
                            device float* fin [[buffer(7)]],
                            constant DeltaParams& p [[buffer(8)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[DELTA_SG * 32];
  const int hi = int(tg.y);
  const int j = int(tg.x) * 32 + int(lane);
  const bool col = j < p.dv;
  float s[R];
  UNROLL
  for (int r = 0; r < R; ++r) s[r] = 0.0f;
  const int blocks = (p.t + DELTA_BLOCK - 1) / DELTA_BLOCK;
  for (int t = 0; t < p.t; ++t) {
    if (p.keep && t % DELTA_BLOCK == 0)
      storeColumn<R>(s, ck + p.cOff + (hi * blocks + t / DELTA_BLOCK) * p.dk * p.dv, p.dk, p.dv, j, sg);
    const int base = t * p.h + hi;
    float a[R], kk[R];
    rowValues<R>(g, p.gOff, p.gw, k, p.kOff, p.dk, base, sg, a, kk);
    deltaStep<R>(s, a, kk, col ? v[p.vOff + base * p.dv + j] : 0.0f, beta[p.bOff + base], red, sg, lane);
    if (p.reads) {
      float part = 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int i = int(sg) + DELTA_SG * r;
        part += s[r] * (i < p.dk ? q[p.qOff + base * p.dk + i] : 0.0f);
      }
      const float out = columnSum(part, red, sg, lane);
      if (sg == 0 && col) o[p.oOff + base * p.dv + j] = out;
    }
  }
  if (p.final_) storeColumn<R>(s, fin + p.fOff + hi * p.dk * p.dv, p.dk, p.dv, j, sg);
}

struct DeltaGradParams {
  int t; int h; int dk; int dv; int gw; int groups;
  int reads; int hasFinal;
  int dOff; int qOff; int kOff; int vOff; int gOff; int bOff; int cOff; int fOff;
  int dvOff;
};

// The backward pass of one head's column group (nim-compute's cpu/delta.nim
// gives the formulas): each block of DELTA_BLOCK tokens is redone from its
// checkpoint into `hist`, then walked backwards. The sums over columns of dq,
// dk, dg (and dbeta) are this group's share, written to `part` as
// [what][group][t][h][i] for `k_delta_reduce`; dv is the group's own.
template <int R>
kernel void k_delta_backward(device const float* dOut [[buffer(0)]],
                             device const float* q [[buffer(1)]],
                             device const float* k [[buffer(2)]],
                             device const float* v [[buffer(3)]],
                             device const float* g [[buffer(4)]],
                             device const float* beta [[buffer(5)]],
                             device const float* ck [[buffer(6)]],
                             device const float* dFinal [[buffer(7)]],
                             device float* hist [[buffer(8)]],
                             device float* part [[buffer(9)]],
                             device float* dv [[buffer(10)]],
                             constant DeltaGradParams& p [[buffer(11)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[DELTA_SG * 32];
  const int grp = int(tg.x);
  const int hi = int(tg.y);
  const int j = grp * 32 + int(lane);
  const bool col = j < p.dv;
  const int sd = p.dk * p.dv;
  // part's four regions: dq, dk, dg (rows; dg of width 1 when gw is 1), dbeta
  const int rowsPart = p.groups * p.t * p.h * p.dk;
  device float* pq = part;
  device float* pk = part + rowsPart;
  device float* pg = part + 2 * rowsPart;
  device float* pb = part + 3 * rowsPart;
  device float* mine = hist + (hi * p.groups + grp) * (DELTA_BLOCK + 1) * p.dk * 32;
  // The history keeps this group's 32 columns only: [state][i][lane].
  float ds[R];
  if (p.hasFinal) loadColumn<R>(ds, dFinal + p.fOff + hi * sd, p.dk, p.dv, j, sg);
  else {
    UNROLL
    for (int r = 0; r < R; ++r) ds[r] = 0.0f;
  }
  const int blocks = (p.t + DELTA_BLOCK - 1) / DELTA_BLOCK;
  for (int b = blocks - 1; b >= 0; --b) {
    const int t0 = b * DELTA_BLOCK;
    const int t1 = min(p.t, t0 + DELTA_BLOCK);
    float s[R];
    loadColumn<R>(s, ck + p.cOff + (hi * blocks + b) * sd, p.dk, p.dv, j, sg);
    storeColumn<R>(s, mine, p.dk, 32, int(lane), sg);
    for (int t = t0; t < t1; ++t) {
      const int base = t * p.h + hi;
      float a[R], kk[R];
      rowValues<R>(g, p.gOff, p.gw, k, p.kOff, p.dk, base, sg, a, kk);
      deltaStep<R>(s, a, kk, col ? v[p.vOff + base * p.dv + j] : 0.0f, beta[p.bOff + base], red, sg, lane);
      storeColumn<R>(s, mine + (t - t0 + 1) * p.dk * 32, p.dk, 32, int(lane), sg);
    }
    for (int t = t1 - 1; t >= t0; --t) {
      const int m = t - t0;
      const int base = t * p.h + hi;
      const float bt = beta[p.bOff + base];
      device const float* sPrev = mine + m * p.dk * 32;
      device const float* sNow = mine + (m + 1) * p.dk * 32;
      float a[R], kk[R];
      rowValues<R>(g, p.gOff, p.gw, k, p.kOff, p.dk, base, sg, a, kk);
      const float vv = col ? v[p.vOff + base * p.dv + j] : 0.0f;
      const float dO = (p.reads && col) ? dOut[p.dOff + base * p.dv + j] : 0.0f;
      // u = S'^T k and d = beta (v - u), from the state before the token
      float u = 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int i = int(sg) + DELTA_SG * r;
        if (i < p.dk) u += sPrev[i * 32 + int(lane)] * (a[r] * kk[r]);
      }
      u = columnSum(u, red, sg, lane);
      const float d = bt * (vv - u);
      // the read-out's gradient into dS; dd = dS^T k
      float dd = 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int i = int(sg) + DELTA_SG * r;
        const float qi = (p.reads && i < p.dk) ? q[p.qOff + base * p.dk + i] : 0.0f;
        ds[r] += qi * dO;
        dd += ds[r] * kk[r];
      }
      dd = columnSum(dd, red, sg, lane);
      const float du = -bt * dd;
      if (sg == 0 && col) dv[p.dvOff + base * p.dv + j] = bt * dd;
      // dbeta's share of the group: sum over its columns of dd (v - u)
      const float db = simd_sum(col ? dd * (vv - u) : 0.0f);
      if (sg == 0 && lane == 0) pb[(grp * p.t + t) * p.h + hi] = db;
      // the rows: dq = S dO, dk = dS d + a S'^T du, da = (dS + k du) . S_prev, then dS = a (dS + k du)
      float dgShare = 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int i = int(sg) + DELTA_SG * r;
        const bool row = i < p.dk;
        const float sp = row ? sPrev[i * 32 + int(lane)] : 0.0f;
        const float sn = row ? sNow[i * 32 + int(lane)] : 0.0f;
        const float dqi = simd_sum(sn * dO);
        const float dk1 = simd_sum(ds[r] * d);
        const float dk2 = simd_sum(sp * du);
        const float dSp = ds[r] + kk[r] * du;
        const float da = simd_sum(dSp * sp);
        ds[r] = a[r] * dSp;
        const int at = ((grp * p.t + t) * p.h + hi) * p.dk + i;
        if (lane == 0 && row) {
          pq[at] = dqi;
          pk[at] = dk1 + a[r] * dk2;
          if (p.gw != 1) pg[at] = da * a[r];
        }
        if (row) dgShare += da * a[r];
      }
      if (p.gw == 1) {
        // a per-head decay: the sum over the rows, in simdgroup order
        const float total = columnSum(lane == 0 ? dgShare : 0.0f, red, sg, lane);
        if (sg == 0 && lane == 0) pg[(grp * p.t + t) * p.h + hi] = total;
      }
    }
  }
}

// dq, dk, dg and dbeta: the column groups' shares added in group order.
struct DeltaReduceParams {
  int t; int h; int dk; int gw; int groups; int reads;
  int dqOff; int dkOff; int dgOff; int dbOff;
};

kernel void k_delta_reduce(device const float* part [[buffer(0)]],
                           device float* dq [[buffer(1)]],
                           device float* dk [[buffer(2)]],
                           device float* dg [[buffer(3)]],
                           device float* dbeta [[buffer(4)]],
                           constant DeltaReduceParams& p [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
  const int rows = p.t * p.h * p.dk;
  const int rowsPart = p.groups * rows;
  const int e = int(gid);
  float sq = 0.0f, sk = 0.0f;
  for (int grp = 0; grp < p.groups; ++grp) {
    sq += part[grp * rows + e];
    sk += part[rowsPart + grp * rows + e];
  }
  if (p.reads) dq[p.dqOff + e] = sq;
  dk[p.dkOff + e] = sk;
  const int gwRows = p.gw == 1 ? p.t * p.h : rows;
  if (e < gwRows) {
    float sg_ = 0.0f;
    for (int grp = 0; grp < p.groups; ++grp) sg_ += part[2 * rowsPart + grp * (p.gw == 1 ? p.t * p.h : rows) + e];
    dg[p.dgOff + e] = sg_;
  }
  if (e < p.t * p.h) {
    float sb = 0.0f;
    for (int grp = 0; grp < p.groups; ++grp) sb += part[3 * rowsPart + grp * p.t * p.h + e];
    dbeta[p.dbOff + e] = sb;
  }
}

#define DELTA_INSTANCE(R) \
  template [[host_name("k_delta_forward_" #R)]] kernel void k_delta_forward<R>( \
    device const float*, device const float*, device const float*, device const float*, \
    device const float*, device float*, device float*, device float*, constant DeltaParams&, uint2, uint, uint); \
  template [[host_name("k_delta_backward_" #R)]] kernel void k_delta_backward<R>( \
    device const float*, device const float*, device const float*, device const float*, \
    device const float*, device const float*, device const float*, device const float*, device float*, \
    device float*, device float*, constant DeltaGradParams&, uint2, uint, uint);
DELTA_INSTANCE(1)
DELTA_INSTANCE(2)
DELTA_INSTANCE(4)
DELTA_INSTANCE(8)

// --- causal depthwise convolution -----------------------------------------

struct ConvParams { int t; int c; int k; int hasDx; int hasDw; int xOff; int wOff; int yOff; int gOff; int dxOff; int dwOff; };

// One thread per output: y[t, c] = sum_j w[c, j] x[t - (K-1) + j, c].
kernel void k_conv1d(device const float* x [[buffer(0)]],
                     device const float* w [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant ConvParams& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  const int ti = int(gid) / p.c, ci = int(gid) % p.c;
  float acc = 0.0f;
  for (int j = 0; j < p.k; ++j) {
    const int src = ti - (p.k - 1) + j;
    if (src >= 0) acc += w[p.wOff + ci * p.k + j] * x[p.xOff + src * p.c + ci];
  }
  y[p.yOff + int(gid)] = acc;
}

// dx[s, c] = sum_j g[s + (K-1) - j, c] w[c, j], one thread per element.
kernel void k_conv1d_dx(device const float* g [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* dx [[buffer(2)]],
                        constant ConvParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  const int s = int(gid) / p.c, ci = int(gid) % p.c;
  float acc = 0.0f;
  for (int j = 0; j < p.k; ++j) {
    const int ti = s + (p.k - 1) - j;
    if (ti < p.t) acc += g[p.gOff + ti * p.c + ci] * w[p.wOff + ci * p.k + j];
  }
  dx[p.dxOff + int(gid)] = acc;
}

// dw[c, j] = sum_t g[t, c] x[t - (K-1) + j, c], one thread per weight, t in order.
kernel void k_conv1d_dw(device const float* g [[buffer(0)]],
                        device const float* x [[buffer(1)]],
                        device float* dw [[buffer(2)]],
                        constant ConvParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  const int ci = int(gid) / p.k, j = int(gid) % p.k;
  float acc = 0.0f;
  for (int ti = 0; ti < p.t; ++ti) {
    const int src = ti - (p.k - 1) + j;
    if (src >= 0) acc += g[p.gOff + ti * p.c + ci] * x[p.xOff + src * p.c + ci];
  }
  dw[p.dwOff + int(gid)] = acc;
}

// --- rows by number -------------------------------------------------------

struct RowsParams { int n; int width; int srcCode; int dstCode; int size; int tOff; int iOff; int dOff; };

// One thread per element of `dst`: its row's element, as `k_copy_bits` (same
// dtype) or `k_convert` would give it.
kernel void k_gather_rows(device const uchar* table [[buffer(0)]],
                          device const int* ids [[buffer(1)]],
                          device uchar* dst [[buffer(2)]],
                          device uint* drops [[buffer(3)]],
                          constant RowsParams& p [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
  const int i = int(gid) / p.width, j = int(gid) % p.width;
  const int so = p.tOff + ids[p.iOff + i] * p.width + j;
  const int dO = p.dOff + int(gid);
  if (p.srcCode == p.dstCode) {
    switch (p.size) {
      case 1: dst[dO] = table[so]; break;
      case 2: ((device ushort*)dst)[dO] = ((device const ushort*)table)[so]; break;
      default: ((device uint*)dst)[dO] = ((device const uint*)table)[so]; break;
    }
  } else if (isIntCode(p.srcCode)) {
    const long v = loadLong(table, p.srcCode, so);
    if (isIntCode(p.dstCode) && p.dstCode != DT_BOOL) {
      long lo, hi;
      intRange(p.dstCode, lo, hi);
      storeLong(dst, p.dstCode, dO, clamp(v, lo, hi));
    } else storeFloat(dst, p.dstCode, dO, p.dstCode == DT_BOOL ? (v != 0 ? 1.0f : 0.0f) : float(v));
  } else {
    const float v = loadFloat(table, p.srcCode, so);
    noteCast(drops, v, p.dstCode);
    storeFloat(dst, p.dstCode, dO, v);
  }
}

// One thread per column: the rows of `src` added to the rows they name, in order.
kernel void k_scatter_add_rows(device const float* src [[buffer(0)]],
                               device const int* ids [[buffer(1)]],
                               device float* dst [[buffer(2)]],
                               constant RowsParams& p [[buffer(3)]],
                               uint j [[thread_position_in_grid]]) {
  for (int i = 0; i < p.n; ++i) {
    const int at = p.dOff + ids[p.iOff + i] * p.width + int(j);
    dst[at] = dst[at] + src[p.tOff + i * p.width + int(j)];
  }
}

// --- L2 normalization -----------------------------------------------------

struct L2Params { int n; float eps; int xOff; int gOff; int yOff; };

// |x| of one row with Kahan's compensation, in float32 (as `rowScale`).
inline float rowNorm(device const float* x, int base, int n) {
  float sum = 0.0f, comp = 0.0f;
  for (int j = 0; j < n; ++j) {
    const float term = x[base + j] * x[base + j] - comp;
    const float t = sum + term;
    comp = (t - sum) - term;
    sum = t;
  }
  return precise::sqrt(sum);
}

kernel void k_l2_normalize(device const float* x [[buffer(0)]],
                           device float* y [[buffer(1)]],
                           constant L2Params& p [[buffer(2)]],
                           uint r [[thread_position_in_grid]]) {
  const int base = int(r) * p.n;
  const float d = nimMax(rowNorm(x, p.xOff + base, p.n), p.eps);
  for (int j = 0; j < p.n; ++j) y[p.yOff + base + j] = x[p.xOff + base + j] / d;
}

kernel void k_l2_normalize_backward(device const float* x [[buffer(0)]],
                                    device const float* g [[buffer(1)]],
                                    device float* dx [[buffer(2)]],
                                    constant L2Params& p [[buffer(3)]],
                                    uint r [[thread_position_in_grid]]) {
  const int base = int(r) * p.n;
  const float norm = rowNorm(x, p.xOff + base, p.n);
  if (norm <= p.eps) {
    for (int j = 0; j < p.n; ++j) dx[p.yOff + base + j] = g[p.gOff + base + j] / p.eps;
    return;
  }
  float dot = 0.0f, comp = 0.0f;
  for (int j = 0; j < p.n; ++j) {
    const float term = g[p.gOff + base + j] * x[p.xOff + base + j] - comp;
    const float t = dot + term;
    comp = (t - dot) - term;
    dot = t;
  }
  dot = dot / (norm * norm);
  for (int j = 0; j < p.n; ++j)
    dx[p.yOff + base + j] = (g[p.gOff + base + j] - x[p.xOff + base + j] * dot) / norm;
}

// --- the Mamba-2 scan -----------------------------------------------------

// The same layout as the delta rule: a threadgroup takes one head and 32 of
// its P columns (lane = p), its DELTA_SG simdgroups the state's N rows
// (n = sg + DELTA_SG * r). Columns are independent in the recurrence; the
// sums over p and over the column groups (dB, dC, ddt, dA) are added in a
// fixed order by `k_ssm_reduce_*`.
#define SSM_BLOCK 64   // nim-compute's ssmCheckpointEvery

struct SsmParams {
  int t; int h; int p; int g; int n; int groups; int keep;
  int xOff; int dtOff; int aOff; int bOff; int cOff; int yOff; int gyOff; int dxOff;
};

template <int R>
kernel void k_ssm_forward(device const float* x [[buffer(0)]],
                          device const float* dt [[buffer(1)]],
                          device const float* a [[buffer(2)]],
                          device const float* b [[buffer(3)]],
                          device const float* c [[buffer(4)]],
                          device float* y [[buffer(5)]],
                          device float* ck [[buffer(6)]],
                          constant SsmParams& q [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[DELTA_SG * 32];
  const int h = int(tg.y);
  const int p = int(tg.x) * 32 + int(lane);
  const bool col = p < q.p;
  const int g = h / (q.h / q.g);
  const int blocks = (q.t + SSM_BLOCK - 1) / SSM_BLOCK;
  float s[R];
  UNROLL
  for (int r = 0; r < R; ++r) s[r] = 0.0f;
  for (int t = 0; t < q.t; ++t) {
    if (q.keep && t % SSM_BLOCK == 0) {
      device float* dst = ck + ((h * blocks + t / SSM_BLOCK) * q.p) * q.n;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int n = int(sg) + DELTA_SG * r;
        if (col && n < q.n) dst[p * q.n + n] = s[r];
      }
    }
    const float step = dt[q.dtOff + t * q.h + h];
    const float decay = precise::exp(step * a[q.aOff + h]);
    const float u = col ? step * x[q.xOff + (t * q.h + h) * q.p + p] : 0.0f;
    float part = 0.0f;
    UNROLL
    for (int r = 0; r < R; ++r) {
      const int n = int(sg) + DELTA_SG * r;
      if (n < q.n) {
        const int k = (t * q.g + g) * q.n + n;
        s[r] = decay * s[r] + u * b[q.bOff + k];
        part += s[r] * c[q.cOff + k];
      }
    }
    const float out = columnSum(part, red, sg, lane);
    if (sg == 0 && col) y[q.yOff + (t * q.h + h) * q.p + p] = out;
  }
}

// The backward pass of one head's column group. `part` holds, per (head,
// group): dB and dC as [t][n], then ddt as [t], then dA; `hist` the states of
// the block being walked back, [state][n][lane].
template <int R>
kernel void k_ssm_backward(device const float* gy [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           device const float* dt [[buffer(2)]],
                           device const float* a [[buffer(3)]],
                           device const float* b [[buffer(4)]],
                           device const float* c [[buffer(5)]],
                           device const float* ck [[buffer(6)]],
                           device float* hist [[buffer(7)]],
                           device float* part [[buffer(8)]],
                           device float* dx [[buffer(9)]],
                           constant SsmParams& q [[buffer(10)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[DELTA_SG * 32];
  const int h = int(tg.y);
  const int grp = int(tg.x);
  const int unit = h * q.groups + grp;
  const int p = grp * 32 + int(lane);
  const bool col = p < q.p;
  const int g = h / (q.h / q.g);
  const int blocks = (q.t + SSM_BLOCK - 1) / SSM_BLOCK;
  const int units = q.h * q.groups;
  device float* pb = part + unit * q.t * q.n;
  device float* pc = part + (units + unit) * q.t * q.n;
  device float* pdt = part + 2 * units * q.t * q.n + unit * q.t;
  device float* pa = part + 2 * units * q.t * q.n + units * q.t + unit;
  device float* mine = hist + unit * (SSM_BLOCK + 1) * q.n * 32;
  const float ah = a[q.aOff + h];
  float grad[R];
  UNROLL
  for (int r = 0; r < R; ++r) grad[r] = 0.0f;
  float daAcc = 0.0f;
  for (int blk = blocks - 1; blk >= 0; --blk) {
    const int first = blk * SSM_BLOCK;
    const int last = min(q.t, first + SSM_BLOCK);
    float s[R];
    device const float* src = ck + ((h * blocks + blk) * q.p) * q.n;
    UNROLL
    for (int r = 0; r < R; ++r) {
      const int n = int(sg) + DELTA_SG * r;
      s[r] = (col && n < q.n) ? src[p * q.n + n] : 0.0f;
      if (n < q.n) mine[n * 32 + int(lane)] = s[r];
    }
    for (int t = first; t < last; ++t) {
      const float step = dt[q.dtOff + t * q.h + h];
      const float decay = precise::exp(step * ah);
      const float u = col ? step * x[q.xOff + (t * q.h + h) * q.p + p] : 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int n = int(sg) + DELTA_SG * r;
        if (n < q.n) {
          s[r] = decay * s[r] + u * b[q.bOff + (t * q.g + g) * q.n + n];
          mine[((t - first + 1) * q.n + n) * 32 + int(lane)] = s[r];
        }
      }
    }
    for (int t = last - 1; t >= first; --t) {
      const int j = t - first + 1;
      const float step = dt[q.dtOff + t * q.h + h];
      const float decay = precise::exp(step * ah);
      const float gv = col ? gy[q.gyOff + (t * q.h + h) * q.p + p] : 0.0f;
      const float xv = col ? x[q.xOff + (t * q.h + h) * q.p + p] : 0.0f;
      float decayPart = 0.0f, duPart = 0.0f;
      UNROLL
      for (int r = 0; r < R; ++r) {
        const int n = int(sg) + DELTA_SG * r;
        const bool row = n < q.n;
        const int k = (t * q.g + g) * q.n + n;
        const float sNow = row ? mine[(j * q.n + n) * 32 + int(lane)] : 0.0f;
        const float sPrev = row ? mine[((j - 1) * q.n + n) * 32 + int(lane)] : 0.0f;
        const float bn = row ? b[q.bOff + k] : 0.0f;
        grad[r] += gv * (row ? c[q.cOff + k] : 0.0f);
        const float dcn = simd_sum(sNow * gv);
        const float dbn = simd_sum(grad[r] * step * xv);
        if (lane == 0 && row) {
          pc[t * q.n + n] = dcn;
          pb[t * q.n + n] = dbn;
        }
        decayPart += grad[r] * sPrev;
        duPart += grad[r] * bn;
      }
      const float du = columnSum(duPart, red, sg, lane);
      const float dDecay = simd_sum(columnSum(decayPart, red, sg, lane));
      if (sg == 0 && col) dx[q.dxOff + (t * q.h + h) * q.p + p] = du * step;
      const float ddt = simd_sum(col ? du * xv : 0.0f) + dDecay * decay * ah;
      if (sg == 0 && lane == 0) pdt[t] = ddt;
      daAcc += dDecay * decay * step;
      UNROLL
      for (int r = 0; r < R; ++r) grad[r] *= decay;
    }
  }
  if (sg == 0 && lane == 0) pa[0] = daAcc;
}

struct SsmReduceParams {
  int t; int h; int g; int n; int groups;
  int hasDt; int hasA; int hasB; int hasC;
  int dtOff; int aOff; int bOff; int cOff;
};

// dB and dC: per (t, g, n), the heads of the group and their column groups in order.
kernel void k_ssm_reduce_bc(device const float* part [[buffer(0)]],
                            device float* db [[buffer(1)]],
                            device float* dc [[buffer(2)]],
                            constant SsmReduceParams& q [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
  const int e = int(gid);
  const int n = e % q.n, g = (e / q.n) % q.g, t = e / (q.n * q.g);
  const int perGroup = q.h / q.g;
  const int units = q.h * q.groups;
  float sb = 0.0f, sc = 0.0f;
  for (int h = g * perGroup; h < (g + 1) * perGroup; ++h)
    for (int grp = 0; grp < q.groups; ++grp) {
      const int unit = h * q.groups + grp;
      sb += part[(unit * q.t + t) * q.n + n];
      sc += part[((units + unit) * q.t + t) * q.n + n];
    }
  if (q.hasB) db[q.bOff + e] = sb;
  if (q.hasC) dc[q.cOff + e] = sc;
}

// ddt per (t, h) and dA per h: the column groups in order.
kernel void k_ssm_reduce_dt(device const float* part [[buffer(0)]],
                            device float* ddt [[buffer(1)]],
                            device float* da [[buffer(2)]],
                            constant SsmReduceParams& q [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
  const int e = int(gid);
  const int units = q.h * q.groups;
  device const float* pdt = part + 2 * units * q.t * q.n;
  device const float* pa = pdt + units * q.t;
  const int h = e % q.h, t = e / q.h;
  float s = 0.0f;
  for (int grp = 0; grp < q.groups; ++grp) s += pdt[(h * q.groups + grp) * q.t + t];
  if (q.hasDt) ddt[q.dtOff + e] = s;
  if (q.hasA && t == 0) {
    float sa = 0.0f;
    for (int grp = 0; grp < q.groups; ++grp) sa += pa[h * q.groups + grp];
    da[q.aOff + h] = sa;
  }
}

#define SSM_INSTANCE(R) \
  template [[host_name("k_ssm_forward_" #R)]] kernel void k_ssm_forward<R>( \
    device const float*, device const float*, device const float*, device const float*, \
    device const float*, device float*, device float*, constant SsmParams&, uint2, uint, uint); \
  template [[host_name("k_ssm_backward_" #R)]] kernel void k_ssm_backward<R>( \
    device const float*, device const float*, device const float*, device const float*, \
    device const float*, device const float*, device const float*, device float*, device float*, \
    device float*, constant SsmParams&, uint2, uint, uint);
SSM_INSTANCE(1)
SSM_INSTANCE(2)
SSM_INSTANCE(4)
SSM_INSTANCE(8)

// --- the moving average and AdamW -----------------------------------------

struct EmaParams { int t; int d; int xOff; int pOff; int yOff; int gOff; int dxOff; int dpOff; };

// One thread per column, down the rows.
kernel void k_ema_scan(device const float* x [[buffer(0)]],
                       device const float* p [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant EmaParams& q [[buffer(3)]],
                       uint j [[thread_position_in_grid]]) {
  float prev = 0.0f;
  for (int i = 0; i < q.t; ++i) {
    const float pt = p[q.pOff + i];
    prev = pt * x[q.xOff + i * q.d + int(j)] + (1.0f - pt) * prev;
    y[q.yOff + i * q.d + int(j)] = prev;
  }
}

// One thread per column, up the rows: dx, and each row's share of dp in `part`
// ([t][d]), which `k_ema_dp` adds across the columns in order.
kernel void k_ema_scan_backward(device const float* gy [[buffer(0)]],
                                device const float* x [[buffer(1)]],
                                device const float* p [[buffer(2)]],
                                device const float* y [[buffer(3)]],
                                device float* dx [[buffer(4)]],
                                device float* part [[buffer(5)]],
                                constant EmaParams& q [[buffer(6)]],
                                uint j [[thread_position_in_grid]]) {
  float carry = 0.0f;
  for (int i = q.t - 1; i >= 0; --i) {
    const float pNext = i + 1 < q.t ? p[q.pOff + i + 1] : 0.0f;
    const float a = gy[q.gOff + i * q.d + int(j)] + (1.0f - pNext) * carry;
    carry = a;
    dx[q.dxOff + i * q.d + int(j)] = p[q.pOff + i] * a;
    const float prev = i > 0 ? y[q.yOff + (i - 1) * q.d + int(j)] : 0.0f;
    part[i * q.d + int(j)] = a * (x[q.xOff + i * q.d + int(j)] - prev);
  }
}

kernel void k_ema_dp(device const float* part [[buffer(0)]],
                     device float* dp [[buffer(1)]],
                     constant EmaParams& q [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
  float s = 0.0f;
  for (int j = 0; j < q.d; ++j) s += part[int(i) * q.d + j];
  dp[q.dpOff + int(i)] = s;
}

struct AdamParams { float lr; float beta1; float beta2; float eps; float wd; float c1; float c2; float rest1; float rest2; int vOff; int mOff; int sOff; int gOff; };

// One thread per value. c1, c2 (the bias corrections) and rest1, rest2 (1 - beta1, 1 - beta2)
// are formed on the host in float64 and rounded once: 1.0f - beta2 would cancel.
kernel void k_adamw(device float* values [[buffer(0)]],
                    device float* m [[buffer(1)]],
                    device float* v [[buffer(2)]],
                    device const float* grad [[buffer(3)]],
                    constant AdamParams& q [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
  const float g = grad[q.gOff + int(i)];
  const float mi = q.beta1 * m[q.mOff + int(i)] + q.rest1 * g;
  const float vi = q.beta2 * v[q.sOff + int(i)] + q.rest2 * g * g;
  m[q.mOff + int(i)] = mi;
  v[q.sOff + int(i)] = vi;
  const float x = values[q.vOff + int(i)];
  const float decayed = q.wd == 0.0f ? x : x * (1.0f - q.lr * q.wd);
  values[q.vOff + int(i)] = decayed - q.lr * (mi / q.c1) / (precise::sqrt(vi / q.c2) + q.eps);
}
