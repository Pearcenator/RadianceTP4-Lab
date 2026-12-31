#include "r4d.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_twoshot_4rank_i8g32.h"
#include <stdexcept>
#include <string>

extern "C" void r4d_ar_twoshot_4rank_i8g32(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride_bytes,
    long inp, long out, long n_elem, long rank, long stream, long nblocks,
    long nthreads, long drain, long acq, long pub, long gate, long gate_ctr,
    long chain, long pieces, long stage2, const int* shard_weights) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  r4d_i8g32_4::launch_4rank_i8g32(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes,
                                  inp, out, n_elem, 0L, rank, stream, nblocks, nthreads, drain,
                                  acq, pub, gate, gate_ctr, shard_weights, pieces,
                                  chain != 0, false, {}, stage2 != 0);
}

extern "C" int r4d_ar_twoshot_4rank_i8g32_ok(long n_elem, long dtype, long slot_stride_bytes,
                                              const int* shard_weights, long stage2) {
  return r4d_i8g32_4::r4d_ar_twoshot_4rank_i8g32_ok(n_elem, dtype, slot_stride_bytes,
                                                    shard_weights, stage2 != 0) ? 1 : 0;
}

extern "C" void r4d_ar_wres_write_4rank_i8g32(
    long peer_scratch0, long peer_scratch1, long peer_scratch2,
    long peer_flags0, long peer_flags1, long peer_flags2,
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride_bytes,
    long u, long u2, long wl, long rl, long s_buf,
    long M, long n, long ns, long sld, long wbf16, long wst, long rbf16, long rst,
    double mf, long rank, long stream, long nblocks, long nthreads,
    long drain, long acq, long pub, long gate, long gate_ctr, long chain, long stage2) {
  const long ps[3] = {peer_scratch0, peer_scratch1, peer_scratch2};
  const long pf[3] = {peer_flags0, peer_flags1, peer_flags2};
  const long n_elem = M * n;
  const long pieces = (n_elem >= 4000000L) ? 2L : 1L;
  r4d_coded4::Wres4Args wres{};
  wres.u2_4   = (const int4*)u2;
  wres.s_buf  = (unsigned short*)s_buf;
  wres.wl     = (const void*)wl;
  wres.rl     = (const void*)rl;
  wres.sld    = sld;
  wres.wst    = wst;
  wres.rst    = rst;
  wres.n      = (int)n;
  wres.n8     = (int)(n >> 3);
  wres.inv_n8 = (uint32_t)(((uint64_t)1 << 32) / (uint64_t)(n >> 3));
  wres.ns     = (int)ns;
  wres.wbf16  = (int)wbf16;
  wres.rbf16  = (int)rbf16;
  wres.mf     = (float)mf;
  r4d_i8g32_4::launch_4rank_i8g32(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride_bytes,
                                  u, u, n_elem, 0L, rank, stream, nblocks, nthreads, drain,
                                  acq, pub, gate, gate_ctr, nullptr, pieces, chain != 0,
                                  true, wres, stage2 != 0);
}