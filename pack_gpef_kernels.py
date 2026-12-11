"""Triton kernels for packed GPEF (pack_rr.py methods pgpef_tri@eEgG; Henry 2026-12-08: real GPEF runtime/memory).

Storage per matrix (m, n), groups = G contiguous entries of the row-major flattened matrix (as team_ext / team_grp):
  p    (m, n/4) uint8  2-bit symbol k in 0..3 at bits 2*(j%4) of byte j//4 (same layout as pack_kernels.py)
  a, b (m*n/G,) fp32   per-group codebook {-a, -b, b, a}
  e    E=4: (m*n/2,) uint8, two signed 4-bit errors per byte (nibble = err + 8); E=8: (m*n,) int8; E=0: none
  weight = decode(k, a, b) = (-a, -b, b, a)[k]

  gmm_xwt(x, p, a, b, G)   y  = x @ W^T   forward             (W never materialized: decoded tile by tile)
  gmm_xw(dy, p, a, b, G)   dx = dy @ W    backward input grad
  gunpack_bf16(p, a, b, G) bf16 W, for the unpack + cuBLAS path (chosen per shape when faster, as pack_kernels._pick)
  gpef_update(...)         team_ext.GPEF.step in one fused pass per block of groups: per-group rms-normalized clamped
                           step in units of a, + error feedback, two (least-squares codebook fit + projection to the
                           bounds, nearest symbol) passes, new error; writes p, a, b, e in place.
Math follows team_ext.GPEF.step / fit_for_symbols / fit_project / nearest line by line; only the order of the per-group
float sums differs (tl.sum vs torch), so results match the torch reference to float rounding (test_pack_gpef.py)."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import pack_kernels as PK


@triton.jit
def _decode(c, a, b):
    return tl.where(c == 0, -a, tl.where(c == 1, -b, tl.where(c == 2, b, a)))


@triton.autotune(configs=PK._cfgs(), key=["M", "N", "K", "G"])
@triton.jit
def _gmm_xwt(X, P, A, B, Y, M, N, K, sxm, sym, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[M, N] = X[M, K] @ W[N, K]^T ; W packed along K: P[N, K/4]; group of W[n, k] = (n*K + k) // G
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K4 = K // 4
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = (rn[None, :] < N) & (rk[:, None] < K)
        x = tl.load(X + rm[:, None] * sxm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.)
        byt = tl.load(P + rn[None, :] * K4 + (rk[:, None] // 4), mask=mk, other=0)
        c = (byt >> ((rk[:, None] % 4) * 2).to(tl.uint8)) & 3
        gi = (rn[None, :] * K + rk[:, None]) // G
        av = tl.load(A + gi, mask=mk, other=0.)
        bv = tl.load(B + gi, mask=mk, other=0.)
        acc = tl.dot(x, _decode(c, av, bv).to(tl.bfloat16), acc)
    tl.store(Y + rm[:, None] * sym + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.autotune(configs=PK._cfgs(), key=["M", "N", "K", "G"])
@triton.jit
def _gmm_xw(D, P, A, B, Y, M, N, K, sdm, sym, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[M, N] = D[M, K] @ W[K, N] ; W packed along N: P[K, N/4]; group of W[k, n] = (k*N + n) // G
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    N4 = N // 4
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mk = (rk[:, None] < K) & (rn[None, :] < N)
        d = tl.load(D + rm[:, None] * sdm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.)
        byt = tl.load(P + rk[:, None] * N4 + (rn[None, :] // 4), mask=mk, other=0)
        c = (byt >> ((rn[None, :] % 4) * 2).to(tl.uint8)) & 3
        gi = (rk[:, None] * N + rn[None, :]) // G
        av = tl.load(A + gi, mask=mk, other=0.)
        bv = tl.load(B + gi, mask=mk, other=0.)
        acc = tl.dot(d, _decode(c, av, bv).to(tl.bfloat16), acc)
    tl.store(Y + rm[:, None] * sym + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _gunpack(P, A, B, W, nel, G: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = e < nel
    byt = tl.load(P + e // 4, mask=msk, other=0)
    c = (byt >> ((e % 4) * 2).to(tl.uint8)) & 3
    av = tl.load(A + e // G, mask=msk, other=0.)
    bv = tl.load(B + e // G, mask=msk, other=0.)
    tl.store(W + e, _decode(c, av, bv).to(tl.bfloat16), mask=msk)


@triton.jit
def _fit(x, sa, sb, a, b, amin, amax, bmin, gap):
    """team_ext.fit_for_symbols + fit_project for one block of groups (rows); sa, sb: +-1/0 indicator tensors."""
    na = tl.sum(sa * sa, axis=1)
    nb = tl.sum(sb * sb, axis=1)
    ua = tl.where(na > 0, tl.sum(sa * x, axis=1) / tl.maximum(na, 1e-8), a)
    ub = tl.where(nb > 0, tl.sum(sb * x, axis=1) / tl.maximum(nb, 1e-8), b)
    ha = tl.maximum(tl.maximum(na, 1e-8), 1e-20)
    hb = tl.maximum(tl.maximum(nb, 1e-8), 1e-20)
    valid = (ua >= amin) & (ua <= amax) & (ub >= bmin) & (ub <= ua - gap)
    a1 = amin + 0. * ua
    b1 = tl.maximum(tl.minimum(ub, amin - gap), bmin)
    a2 = amax + 0. * ua
    b2 = tl.maximum(tl.minimum(ub, amax - gap), bmin)
    b3 = bmin + 0. * ua
    a3 = tl.maximum(tl.minimum(ua, amax), amin)
    b4 = tl.minimum(tl.maximum((ha * (ua - gap) + hb * ub) / (ha + hb), tl.maximum(bmin, amin - gap)), amax - gap)
    a4 = b4 + gap
    best = tl.where(valid, 0., float("inf"))                 # candidate 0 = (ua, ub): cost 0 when valid
    ra, rb = ua, ub
    c1 = ha * (a1 - ua) * (a1 - ua) + hb * (b1 - ub) * (b1 - ub)
    t = c1 < best
    ra, rb, best = tl.where(t, a1, ra), tl.where(t, b1, rb), tl.where(t, c1, best)
    c2 = ha * (a2 - ua) * (a2 - ua) + hb * (b2 - ub) * (b2 - ub)
    t = c2 < best
    ra, rb, best = tl.where(t, a2, ra), tl.where(t, b2, rb), tl.where(t, c2, best)
    c3 = ha * (a3 - ua) * (a3 - ua) + hb * (b3 - ub) * (b3 - ub)
    t = c3 < best
    ra, rb, best = tl.where(t, a3, ra), tl.where(t, b3, rb), tl.where(t, c3, best)
    c4 = ha * (a4 - ua) * (a4 - ua) + hb * (b4 - ub) * (b4 - ub)
    t = c4 < best
    ra, rb = tl.where(t, a4, ra), tl.where(t, b4, rb)
    return ra, rb


@triton.jit
def _nearest(x, a, b):
    th = ((a + b) * .5)[:, None]
    return (x >= -th).to(tl.uint8) + (x >= 0).to(tl.uint8) + (x >= th).to(tl.uint8)


@triton.jit
def _gpef_update(P, A, B, ERR, GW, CNT, ngroups, lr, span, step_e, levels,
                 G: tl.constexpr, BG: tl.constexpr, E: tl.constexpr):
    gid = tl.program_id(0) * BG + tl.arange(0, BG)          # (BG,) group ids
    gm = gid < ngroups
    j = tl.arange(0, G)
    e = gid[:, None] * G + j[None, :]                        # (BG, G) flat entry index
    msk = gm[:, None] & (j[None, :] < G)
    byt = tl.load(P + e // 4, mask=msk, other=0)
    k = (byt >> ((e % 4) * 2).to(tl.uint8)) & 3
    a = tl.load(A + gid, mask=gm, other=1.)
    b = tl.load(B + gid, mask=gm, other=0.)
    g = tl.load(GW + e, mask=msk, other=0.).to(tl.float32)
    rms = tl.sqrt(tl.sum(g * g, axis=1) / G + 1e-12)
    x = _decode(k, a[:, None], b[:, None]) - (lr * a)[:, None] * tl.minimum(tl.maximum(g / rms[:, None], -4.), 4.)
    if E == 4:
        eb = tl.load(ERR + e // 2, mask=msk, other=0)
        err = (((eb >> ((e % 2) * 4).to(tl.uint8)) & 15).to(tl.int32) - 8).to(tl.float32)
        x = x + err * step_e
    if E == 8:
        err = tl.load(ERR + e, mask=msk, other=0).to(tl.float32)
        x = x + err * step_e
    amin = tl.maximum(span / 4, 0. + span * 1e-6)
    amax = span * 4
    gap = span * 1e-6
    kk = k
    for _ in tl.static_range(2):
        sa = (kk == 3).to(tl.float32) - (kk == 0).to(tl.float32)
        sb = (kk == 2).to(tl.float32) - (kk == 1).to(tl.float32)
        a, b = _fit(x, sa, sb, a, b, amin, amax, 0., gap)
        kk = _nearest(x, a, b)
    if E != 0:
        r = (x - _decode(kk, a[:, None], b[:, None])) / span * levels
        q = libdevice.rint(tl.minimum(tl.maximum(r, -levels), levels)).to(tl.int32)
        if E == 4:
            nib = tl.reshape(((q + 8) << ((e % 2) * 4)).to(tl.int32), (BG * G // 2, 2))
            ob = tl.sum(nib, axis=1).to(tl.uint8)
            eo = tl.program_id(0) * (BG * G // 2) + tl.arange(0, BG * G // 2)
            tl.store(ERR + eo, ob, mask=eo < ngroups * G // 2)
        else:
            tl.store(ERR + e, q.to(tl.int8), mask=msk)
    sh = tl.reshape((kk.to(tl.int32) << ((e % 4) * 2)), (BG * G // 4, 4))
    ob = tl.sum(sh, axis=1).to(tl.uint8)
    bo = tl.program_id(0) * (BG * G // 4) + tl.arange(0, BG * G // 4)
    tl.store(P + bo, ob, mask=bo < ngroups * G // 4)
    tl.store(A + gid, a, mask=gm)
    tl.store(B + gid, b, mask=gm)
    tl.atomic_add(CNT, tl.sum(tl.sum(tl.where(msk & (kk != k), 1, 0), axis=1), axis=0))


def gmm_xwt(x, p, a, b, G):
    M, K = x.shape
    N = p.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    grid = lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))
    _gmm_xwt[grid](x, p, a, b, y, M, N, K, x.stride(0), y.stride(0), G=G)
    return y


def gmm_xw(dy, p, a, b, G):
    M, K = dy.shape
    N = p.shape[1] * 4
    y = torch.empty(M, N, device=dy.device, dtype=torch.bfloat16)
    grid = lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))
    _gmm_xw[grid](dy, p, a, b, y, M, N, K, dy.stride(0), y.stride(0), G=G)
    return y


def gunpack_bf16(p, a, b, G):
    m, n4 = p.shape
    w = torch.empty(m, n4 * 4, device=p.device, dtype=torch.bfloat16)
    _gunpack[(triton.cdiv(m * n4 * 4, 1024),)](p, a, b, w, m * n4 * 4, G=G, BLOCK=1024)
    return w


def gpef_update(p, a, b, err, gw, cnt, lr, span, E, G):
    """In place on p, a, b, err (err may be None for E=0). gw (m, n) contiguous bf16/fp32. cnt += symbols changed."""
    ng = a.numel()
    levels = float((1 << (E - 1)) - 1) if E else 1.0
    BG = max(1, 1024 // G)
    _gpef_update[(triton.cdiv(ng, BG),)](p, a, b, err if err is not None else a, gw, cnt, ng, float(lr), float(span),
                                         float(span) / levels, levels, G=G, BG=BG, E=E)


_CHOICE = {}


def _pick(kind, t, p, a, b, G):
    key = (kind, t.shape[0], tuple(p.shape), G)
    if key not in _CHOICE:
        if kind == "xwt":
            fused, cub = (lambda: gmm_xwt(t, p, a, b, G)), (lambda: t @ gunpack_bf16(p, a, b, G).T)
        else:
            fused, cub = (lambda: gmm_xw(t, p, a, b, G)), (lambda: t @ gunpack_bf16(p, a, b, G))
        ts = []
        for f in (fused, cub):
            for _ in range(2):
                f()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(5):
                f()
            e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        _CHOICE[key] = "fused" if ts[0] <= ts[1] else "cublas"
    return _CHOICE[key]


def linear_xwt(x, p, a, b, G):
    return gmm_xwt(x, p, a, b, G) if _pick("xwt", x, p, a, b, G) == "fused" else x @ gunpack_bf16(p, a, b, G).T


def linear_xw(dy, p, a, b, G):
    return gmm_xw(dy, p, a, b, G) if _pick("xw", dy, p, a, b, G) == "fused" else dy @ gunpack_bf16(p, a, b, G)
