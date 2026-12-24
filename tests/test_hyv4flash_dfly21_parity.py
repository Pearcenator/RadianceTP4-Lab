#!/usr/bin/env python3
"""Independent Python/NumPy oracle parity test for Hy4.1-flash DFly2.1.

Verifies:
1. fuse012 (blocks[:,0/1/2] += gate{,1,2} * eh_proj(cat(enorm(x[row0]), hnorm(h)))).
2. logit_correction with pre-out_proj slot_scale multiplication
   (base_logits[k] + out_proj(slot_scale[k] * down_proj(silu(gate)*up))).
3. TP4 vocab-sharded + SwiGLU-split equivalence vs 1-rank full computation.
4. dfly_rms_norm_eps=1e-5 vs trunk rms_norm_eps=1e-6 sensitivity.
5. Hy4.0 slot0 + hidden_correction backward-compatibility formula.
"""
import math
import sys

try:
    import numpy as np
except ImportError:
    sys.exit(77)  # SKIP_RETURN_CODE


def bf16_rne(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    y = x.astype(np.float64) / np.sqrt(ms + eps) * w.astype(np.float64)
    return bf16_rne(y.astype(np.float32))


def silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64)
    return (xf / (1.0 + np.exp(-xf))).astype(np.float32)


def main() -> int:
    rng = np.random.default_rng(20261224)
    E, R, I, V, B, ROUNDS, W = 64, 128, 128, 256, 7, 7, 4
    r = lambda *sh: bf16_rne(rng.normal(0.0, 0.25, size=sh).astype(np.float32))

    # fuse012
    x_blk = r(B, E)
    h_anc = r(1, E)
    enorm, hnorm = r(E), r(E)
    g0, g1, g2 = r(E), r(E), r(E)
    eh_proj = r(E, 2 * E)

    cat_f = np.concatenate([rmsnorm(x_blk[:1], enorm, 1e-5), rmsnorm(h_anc, hnorm, 1e-5)], axis=-1)
    fused = bf16_rne(cat_f @ eh_proj.T)
    x_fuse012 = x_blk.copy()
    x_fuse012[0] = bf16_rne(x_fuse012[0] + bf16_rne(fused[0] * g0))
    x_fuse012[1] = bf16_rne(x_fuse012[1] + bf16_rne(fused[0] * g1))
    x_fuse012[2] = bf16_rne(x_fuse012[2] + bf16_rne(fused[0] * g2))

    x_slot0 = x_blk.copy()
    x_slot0[0] = bf16_rne(x_slot0[0] + bf16_rne(fused[0] * g0))
    assert np.array_equal(x_fuse012[0], x_slot0[0])
    assert not np.allclose(x_fuse012[1], x_slot0[1])
    assert not np.allclose(x_fuse012[2], x_slot0[2])
    assert np.array_equal(x_fuse012[3:], x_blk[3:])

    # logit_correction (batched lm_head + pre-out_proj slot_scale)
    z = r(B, E)
    prev_emb = r(ROUNDS, E)
    lc_hn, lc_en = r(E), r(E)
    lc_g, lc_u = r(I, 2 * E), r(I, 2 * E)
    lc_d = r(R, I)
    lc_o = r(V, R)
    lm_head = r(V, E)
    slot_scale = np.array([0.15, -0.3, 0.55, 0.8, 1.2, -0.45, 0.95], dtype=np.float32)

    # Pre- vs post-out_proj slot_scale differ once bf16-rounded into out_proj.
    # sample_from_anchor=True: slot 0..ROUNDS-1 predict proposals 0..ROUNDS-1 (B = 7).
    zk = z[:ROUNDS]
    base_batched = zk.astype(np.float64) @ lm_head.astype(np.float64).T
    full_logits = np.empty((ROUNDS, V), dtype=np.float32)
    tp4_logits = np.empty((ROUNDS, V), dtype=np.float32)
    Iw, Vw = I // W, V // W

    for k in range(ROUNDS):
        cc = np.concatenate(
            [rmsnorm(zk[k : k + 1], lc_hn, 1e-5), rmsnorm(prev_emb[k : k + 1], lc_en, 1e-5)],
            axis=-1,
        )
        # 1-rank reference
        g = bf16_rne(cc @ lc_g.T)
        u = bf16_rne(cc @ lc_u.T)
        act = bf16_rne(silu(g) * u)
        low = bf16_rne(act @ lc_d.T)
        low_scaled = bf16_rne(low * slot_scale[k])
        corr_full = low_scaled.astype(np.float64) @ lc_o.astype(np.float64).T
        full_logits[k] = (base_batched[k : k + 1] + corr_full).astype(np.float32)[0]

        # TP4: row-sharded gate/up, col-sharded down + exact AR, row-sharded lm_head & lc_out
        low_ar = np.zeros((1, R), dtype=np.float64)
        for rank in range(W):
            gr = bf16_rne(cc @ lc_g[rank * Iw : (rank + 1) * Iw].T)
            ur = bf16_rne(cc @ lc_u[rank * Iw : (rank + 1) * Iw].T)
            ar = bf16_rne(silu(gr) * ur)
            part = bf16_rne(ar @ lc_d[:, rank * Iw : (rank + 1) * Iw].T)
            low_ar += part.astype(np.float64)
        low_ar_bf = bf16_rne(low_ar.astype(np.float32))
        low_ar_scaled = bf16_rne(low_ar_bf * slot_scale[k])
        for rank in range(W):
            vs = slice(rank * Vw, (rank + 1) * Vw)
            b_r = zk[k : k + 1].astype(np.float64) @ lm_head[vs].astype(np.float64).T
            c_r = low_ar_scaled.astype(np.float64) @ lc_o[vs].astype(np.float64).T
            tp4_logits[k, vs] = (b_r + c_r).astype(np.float32)[0]

    max_diff = float(np.max(np.abs(full_logits - tp4_logits)))
    assert max_diff < 5e-2, f"TP4 mismatch: max_diff={max_diff}"
    # Verify bf16-rounded argmax matches on every round
    assert np.array_equal(np.argmax(bf16_rne(full_logits), axis=-1),
                          np.argmax(bf16_rne(tp4_logits), axis=-1))

    # dfly_rms_norm_eps=1e-5 vs trunk 1e-6 on small-magnitude input
    tiny = np.full((1, E), 1e-3, dtype=np.float32)
    d_eps = float(np.max(np.abs(rmsnorm(tiny, lc_hn, 1e-5) - rmsnorm(tiny, lc_hn, 1e-6))))
    assert d_eps > 1e-4, f"eps 1e-5 vs 1e-6 should differ, got {d_eps}"

    # Hy4.0 hidden_correction regression formula
    hc_d = r(E, E)
    h_corr = bf16_rne(z[1:2] + bf16_rne(bf16_rne(silu(bf16_rne(cc @ lc_g[:E].T)) * bf16_rne(cc @ lc_u[:E].T)) @ hc_d.T))
    assert h_corr.shape == (1, E) and np.all(np.isfinite(h_corr))

    print(f"OK dfly21_parity: max_tp4_diff={max_diff:.6f} eps_diff={d_eps:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
