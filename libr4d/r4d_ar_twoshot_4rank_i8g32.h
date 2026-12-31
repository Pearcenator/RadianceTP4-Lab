#pragma once
// r4d_ar_twoshot_4rank_i8g32.h: 4-rank two-shot all-reduce on the symmetric int8 group-32
// wire (r4d_i8g32.h: codes [-127,127] RNE, fp16 RNE scale per 32). Hop 1 encodes each peer
// shard; the owner folds peers in ascending rank order in fp32 (own contribution exact
// BF16->FP32). Hop 2 re-encodes the fold (STAGE2_I8G32, 0.531x wire) or rounds once to BF16
// (0.766x wire); the owner stores the decode of its own hop-2 encode, so every rank holds
// bit-identical bytes. Shards come from r4d_ar_shard_table(ng, 4, weights).
#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_shards.h"
#include "r4d_chain.h"
#include "r4d_ar_wres.h"
#include "r4d_i8g32.h"
#include "r4d_ar_twoshot_4rank_coded_u4.h"

namespace r4d_i8g32_4 {

static constexpr int kGroup = 32;
static constexpr int kEpl   = 8;    // elems per lane
static constexpr int kLpg   = 4;    // lanes per group
static constexpr int kWave  = 32;

struct ShardOff32 {
  int off[5];   // in groups
  int sg;       // longest shard, in groups
};

__device__ __forceinline__ void bf16x8_to_f32(int4 v, float* f) {
  const unsigned w[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    f[2 * j]     = __uint_as_float((w[j] & 0xFFFFu) << 16);
    f[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
  }
}
__device__ __forceinline__ int4 pack_bf16x8_f32(const float* f) {
  int4 o;
  o.x = (int)bf16_pack_hi(bf16_hi_rne_nan(f[0]), bf16_hi_rne_nan(f[1]));
  o.y = (int)bf16_pack_hi(bf16_hi_rne_nan(f[2]), bf16_hi_rne_nan(f[3]));
  o.z = (int)bf16_pack_hi(bf16_hi_rne_nan(f[4]), bf16_hi_rne_nan(f[5]));
  o.w = (int)bf16_pack_hi(bf16_hi_rne_nan(f[6]), bf16_hi_rne_nan(f[7]));
  return o;
}
// Encode one lane's 8 elems of a group: warp-shuffle amax within the 4-lane group,
// fp16 RNE scale (decoded scale used for the codes), codes clamped [-127,127].
__device__ __forceinline__ uint16_t encode_lane(const float* f, uint2* codes_out) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) amax = fmaxf(amax, fabsf(f[i]));
  amax = fmaxf(amax, __shfl_xor(amax, 1, kLpg));
  amax = fmaxf(amax, __shfl_xor(amax, 2, kLpg));
  uint16_t sb = r4d_i8g32::f32_to_f16_bits(amax > 0.f ? amax / 127.0f : 1.0f);
  float dec = r4d_i8g32::f16_bits_to_f32(sb);
  if (dec == 0.f) {  // amax/127 underflowed FP16 to 0: unit scale, all codes 0
    *codes_out = make_uint2(0u, 0u);
    return r4d_i8g32::f32_to_f16_bits(1.0f);
  }
  uint64_t packed = 0;
#pragma unroll
  for (int i = 0; i < kEpl; ++i) {
    float r = fminf(127.f, fmaxf(-127.f, f[i] / dec));
    packed |= (uint64_t)(uint8_t)(int8_t)rintf(r) << (8 * i);
  }
  *codes_out = make_uint2((unsigned)(uint32_t)packed, (unsigned)(uint32_t)(packed >> 32));
  return sb;
}
__device__ __forceinline__ void decode_lane(uint2 codes, uint16_t sb, float* f) {
  const float dec = r4d_i8g32::f16_bits_to_f32(sb);
  const uint64_t packed = (uint64_t)codes.x | ((uint64_t)codes.y << 32);
#pragma unroll
  for (int i = 0; i < kEpl; ++i)
    f[i] = (float)(int8_t)(packed >> (8 * i)) * dec;
}

template <bool PIECED, class CH = R4dUnchained, bool WRES = false, bool STAGE2_I8G32 = true>
__global__ void __launch_bounds__(256)
twoshot_4rank_i8g32_kernel(
    const int4* __restrict__ in4, R4DArWidePeers<char, 3> peers, const char* my_base,
    unsigned int* __restrict__ my_flags, int4* __restrict__ out4,
    unsigned int* __restrict__ seq_ctrs, ShardOff32 sh, long slot_stride_bytes,
    long sc_off_bytes, long b_off_bytes, int rank, int drain, int acq, int pub,
    long long* gate, unsigned int* gate_ctr, int pieces_arg,
    r4d_coded4::Wres4Args wres = {}) {
  if constexpr (CH::on) r4d_chain_wait();
  constexpr int WS = 4;
  constexpr int NPEERS = 3;
  const int pieces = PIECED ? pieces_arg : 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int lig = tid & (kLpg - 1);

  __shared__ unsigned int s_seq, s_slot;
  const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot, (unsigned int)pieces);
  const unsigned int v0 = 2u * s_seq - 1u;
  const int parity = (int)s_slot;

  const int sg = sh.sg;
  const int gpb = (sg + nb - 1) / nb;
  const int gA = b * gpb;
  const int gB = (gA + gpb < sg) ? gA + gpb : sg;
  const int pc = PIECED ? ((gB - gA + pieces - 1) / pieces) : (gB - gA);

  char* pslot[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    pslot[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

  r4d_coded4::Wres4Args wc = wres;
  R4dArWresCoeff wcoef;
  if constexpr (WRES) {
    // seq_take/link_word fenced after the chain wait; re-acquire so the coeff scalar
    // loads sit behind a drained post-acquire s_dcache_inv (chain_scalar_audit).
    if constexpr (CH::on) r4d_chain_acquire();
    r4d_ar_wres_load_coeffs(wc.wl, wc.rl, wc.ns, wc.wbf16, wc.wst, wc.rbf16, wc.rst, wc.mf, wcoef);
  }
  auto wres_store = [&](size_t idx, int4 val) {
    if constexpr (WRES) {
      const uint32_t u = (uint32_t)idx;
      const uint32_t n8 = (uint32_t)wc.n8;
      uint32_t row = __umulhi(u, wc.inv_n8);
      if (row * n8 > u) --row;
      while ((row + 1u) * n8 <= u) ++row;
      r4d_ar_wres_word(wc.s_buf, (int)row, (int)((u - row * n8) << 3), wc.n, wc.ns, wc.sld, val, wcoef);
    }
  };
  auto store_local = [&](size_t unit, int4 val) {
    if constexpr (WRES) wres_store(unit, val);
    else                out4[unit] = val;
  };

  auto push1 = [&](int j) {
    if constexpr (CH::on) r4d_chain_acquire();
    const int pA = gA + j * pc;
    const int pB = pA + pc < gB ? pA + pc : gB;
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int len = sh.off[owner + 1] - sh.off[owner];
      const int e = pB < len ? pB : len;
      if (pA >= e) continue;
      const int4* src = in4 + (size_t)sh.off[owner] * kLpg;
      for (int u = kLpg * pA + tid; u < kLpg * e; u += nt) {
        const int g = u >> 2;
        const int4 v = WRES ? r4d_ar_wres_u_word(in4, wc.u2_4, (int)((size_t)(sh.off[owner] + g) * kLpg + lig))
                            : src[u];
        float f[kEpl];
        bf16x8_to_f32(v, f);
        uint2 codes;
        const uint16_t sb = encode_lane(f, &codes);
        ((uint2*)pslot[p])[u] = codes;
        if (lig == 0) ((uint16_t*)(pslot[p] + sc_off_bytes))[g] = sb;
      }
    }
  };

  auto reduce2 = [&](int j) {
    if constexpr (CH::on) r4d_chain_acquire();
    const int pA = gA + j * pc;
    const int pB = pA + pc < gB ? pA + pc : gB;
    const int my_len = sh.off[rank + 1] - sh.off[rank];
    const int e = pB < my_len ? pB : my_len;
    if (pA >= e) return;
    const int4* my_in = in4 + (size_t)sh.off[rank] * kLpg;
    for (int u = kLpg * pA + tid; u < kLpg * e; u += nt) {
      const int g = u >> 2;
      float acc[kEpl];
#pragma unroll
      for (int i = 0; i < kEpl; ++i) acc[i] = 0.f;
#pragma unroll
      for (int r = 0; r < WS; ++r) {
        float v[kEpl];
        if (r == rank) {
          const int4 w = WRES ? r4d_ar_wres_u_word(in4, wc.u2_4, (int)((size_t)(sh.off[rank] + g) * kLpg + lig))
                              : my_in[u];
          bf16x8_to_f32(w, v);
        } else {
          const char* base = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
          const uint2 c = ((const uint2*)base)[u];
          const uint16_t sb = ((const uint16_t*)(base + sc_off_bytes))[g];
          decode_lane(c, sb, v);
        }
#pragma unroll
        for (int i = 0; i < kEpl; ++i) acc[i] += v[i];
      }
      if constexpr (STAGE2_I8G32) {
        uint2 codes;
        const uint16_t sb = encode_lane(acc, &codes);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
          ((uint2*)(pslot[p] + b_off_bytes))[u] = codes;
          if (lig == 0) ((uint16_t*)(pslot[p] + b_off_bytes + sc_off_bytes))[g] = sb;
        }
        float d[kEpl];
        decode_lane(codes, sb, d);
        store_local((size_t)sh.off[rank] * kLpg + u, pack_bf16x8_f32(d));
      } else {
        const int4 o = pack_bf16x8_f32(acc);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ((int4*)(pslot[p] + b_off_bytes))[u] = o;
        store_local((size_t)sh.off[rank] * kLpg + u, o);
      }
    }
  };

  auto assemble_range = [&](int pA, int pB) {
    if constexpr (CH::on) r4d_chain_acquire();
    for (int p = 0; p < NPEERS; ++p) {
      const int owner = peers.rank[p];
      const int len = sh.off[owner + 1] - sh.off[owner];
      const int e = pB < len ? pB : len;
      if (pA >= e) continue;
      const char* baseB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
      for (int u = kLpg * pA + tid; u < kLpg * e; u += nt) {
        const int g = u >> 2;
        const size_t gun = (size_t)sh.off[owner] * kLpg + u;
        if constexpr (STAGE2_I8G32) {
          const uint2 c = ((const uint2*)baseB)[u];
          const uint16_t sb = ((const uint16_t*)(baseB + sc_off_bytes))[g];
          float v[kEpl];
          decode_lane(c, sb, v);
          store_local(gun, pack_bf16x8_f32(v));
        } else {
          store_local(gun, ((const int4*)baseB)[u]);
        }
      }
    }
  };

  push1(0);
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0, drain, acq, pub);
  for (int j = 0; j < pieces; ++j) {
    reduce2(j);
    if (j + 1 < pieces) push1(j + 1);
    if constexpr (PIECED) {
      if (j > 0) {
        r4d_ar_publish<WS>(peers, b, rank, v0 + 1u + (unsigned int)j, drain, pub);
        const int aA = gA + (j - 1) * pc;
        assemble_range(aA, aA + pc < gB ? aA + pc : gB);
        r4d_ar_await<WS>(peers, my_flags, b, v0 + 1u + (unsigned int)j, acq);
      } else {
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
      }
    } else {
      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub);
    }
  }
  r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, (unsigned int)tid);
  if constexpr (PIECED) {
    const int aA = gA + (pieces - 1) * pc;
    assemble_range(aA, aA + pc < gB ? aA + pc : gB);
  } else {
    assemble_range(gA, gB);
  }
  if constexpr (CH::on) r4d_chain_done();
}

static inline long align16_up(long x) { return (x + 15L) & ~15L; }
static inline long i8g32_sc_off(long sg) { return align16_up(sg * 32L); }
static inline long i8g32_b_off(long sg, bool stage2) {
  (void)stage2;  // B starts at the scales end in both hop-2 forms
  return align16_up(i8g32_sc_off(sg) + sg * 2L);
}
static inline bool r4d_ar_twoshot_4rank_i8g32_ok(long n_elem, long dtype, long slot_stride_bytes,
                                                  const int* shard_weights, bool stage2) {
  if (dtype != 0 || n_elem < 32 || n_elem % 32 != 0) return false;
  long off[5];
  const long sg = r4d_ar_shard_table(n_elem / 32, 4, shard_weights, off);
  if (sg < 4 || sg > 0x7fffffffL) return false;
  const long b_off = i8g32_b_off(sg, stage2);
  return stage2 ? 2 * b_off <= slot_stride_bytes : b_off + align16_up(sg * 64L) <= slot_stride_bytes;
}

static void launch_4rank_i8g32(const long* peer_scratch, const long* peer_flags,
                               long my_scratch, long my_flags, long seq_ctrs,
                               long slot_stride_bytes, long inp, long out, long n_elem,
                               long dtype, long rank, long stream_i, long nblocks,
                               long nthreads, long drain, long acq, long pub, long gate,
                               long gate_ctr, const int* shard_weights, long pieces,
                               bool chain = false, bool use_wres = false,
                               r4d_coded4::Wres4Args wres = {}, bool stage2 = true) {
  if (rank < 0 || rank >= 4) throw std::runtime_error("i8g32 ar: rank out of range");
  if (dtype != 0) throw std::runtime_error("i8g32 ar: only bf16 payloads");
  if (n_elem % 32 != 0) throw std::runtime_error("i8g32 ar: n_elem must be multiple of 32");
  const long ng = n_elem / 32;
  if (ng < 4) throw std::runtime_error("i8g32 ar: fewer groups than ranks");
  long off[5];
  const long sg_l = r4d_ar_shard_table(ng, 4, shard_weights, off);
  ShardOff32 sh{};
  for (int s = 0; s <= 4; ++s) sh.off[s] = (int)off[s];
  sh.sg = (int)sg_l;
  const long sc_off = i8g32_sc_off(sg_l);
  const long b_off = i8g32_b_off(sg_l, stage2);
  if (!r4d_ar_twoshot_4rank_i8g32_ok(n_elem, dtype, slot_stride_bytes, shard_weights, stage2))
    throw std::runtime_error("i8g32 ar: slot stride too small");
  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > sg_l) nb = (int)sg_l;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 256) nt = 256;  // matches __launch_bounds__(256)
  if (nt % 4) nt = (nt / 4) * 4;
  if (pieces < 1 || pieces > R4D_AR_TS_MAX_PIECES)
    throw std::runtime_error("i8g32 ar: pieces out of range");
  const long gpb = (sg_l + nb - 1) / nb;
  const int np = (int)(pieces < gpb ? pieces : gpb);
  R4DArWidePeers<char, 3> peers{};
  for (int i = 0; i < 3; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("i8g32 ar: null peer scratch/flag pointer");
    peers.scratch[i] = (char*)peer_scratch[i];
    peers.flags[i]   = (unsigned int*)peer_flags[i];
    peers.rank[i]    = (i < (int)rank) ? i : i + 1;
  }
  const long slot_bytes = 2L * 4 * slot_stride_bytes;
  const long flag_bytes = (long)nb * 4 * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "i8g32 ar", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "i8g32 ar", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "i8g32 ar", "seq_ctrs");
  for (int i = 0; i < 3; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "i8g32 ar", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "i8g32 ar", "peer flags");
  }
  RadStream st = (RadStream)stream_i;
#define R4D_I8G32_EMIT(PIECED_, CH_, WRES_, ST2_, NP_)                                              R4D_EMIT(st, (twoshot_4rank_i8g32_kernel<PIECED_, CH_, WRES_, ST2_>), dim3((unsigned)nb),                dim3((unsigned)nt), 0, (const int4*)inp, peers, (const char*)my_scratch,                       (unsigned int*)my_flags, (int4*)out, (unsigned int*)seq_ctrs, sh, slot_stride_bytes,           sc_off, b_off, (int)rank, (int)drain, (int)acq, (int)pub, (long long*)gate,                   (unsigned int*)gate_ctr, (int)(NP_), wres)
  int rc = 0;
  if (stage2) {
    if (use_wres) {
      rc = (np > 1)
          ? (chain ? R4D_I8G32_EMIT(true, r4dchain, true, true, np) : R4D_I8G32_EMIT(true, R4dUnchained, true, true, np))
          : (chain ? R4D_I8G32_EMIT(false, r4dchain, true, true, 1) : R4D_I8G32_EMIT(false, R4dUnchained, true, true, 1));
    } else {
      rc = (np > 1)
          ? (chain ? R4D_I8G32_EMIT(true, r4dchain, false, true, np) : R4D_I8G32_EMIT(true, R4dUnchained, false, true, np))
          : (chain ? R4D_I8G32_EMIT(false, r4dchain, false, true, 1) : R4D_I8G32_EMIT(false, R4dUnchained, false, true, 1));
    }
  } else {
    if (use_wres) {
      rc = (np > 1)
          ? (chain ? R4D_I8G32_EMIT(true, r4dchain, true, false, np) : R4D_I8G32_EMIT(true, R4dUnchained, true, false, np))
          : (chain ? R4D_I8G32_EMIT(false, r4dchain, true, false, 1) : R4D_I8G32_EMIT(false, R4dUnchained, true, false, 1));
    } else {
      rc = (np > 1)
          ? (chain ? R4D_I8G32_EMIT(true, r4dchain, false, false, np) : R4D_I8G32_EMIT(true, R4dUnchained, false, false, np))
          : (chain ? R4D_I8G32_EMIT(false, r4dchain, false, false, 1) : R4D_I8G32_EMIT(false, R4dUnchained, false, false, 1));
    }
  }
#undef R4D_I8G32_EMIT
  if (rc != RAD_OK) throw std::runtime_error("i8g32 ar: R4D_EMIT failed");
}

} // namespace r4d_i8g32_4