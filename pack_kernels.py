"""Triton kernels for packed 2-bit RR (pack_rr.py --impl triton).

Storage: p (m, n/4) uint8, code c in 0..3 at bits 2*(j%4) of byte j//4 along the input dim n; weight = alpha*(c - 1.5).

  mm_xwt(x, p, alpha)   y  = x @ W^T   x (M, n) bf16  -> (M, m) bf16   forward
  mm_xw(dy, p, alpha)   dx = dy @ W    dy (M, m) bf16 -> (M, n) bf16   backward (input grad)
  rr_update(p, gw, norm, lr, useed, tphi, cnt)   in-place RR step on p from gw (m, n) bf16, one pass, no sync.
The matmuls never build W: they unpack 2-bit codes tile by tile in registers, multiply exact values {-1.5..1.5}
(bf16-exact) with fp32 accumulation, and scale by alpha once at the end.
u0 for the RR thresholds is tl.rand(useed, flat index): regenerated every step from the per-matrix seed, like the
torch path, but a different stream than torch.Generator (so codes match the harness in law, not bit for bit)."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

PHI = (5 ** .5 - 1) / 2


def _cfgs():
    out = []
    for bm, bn, bk, w, s in [(16, 64, 64, 4, 3), (32, 64, 64, 4, 3), (64, 64, 64, 4, 3), (64, 128, 64, 4, 3),
                             (128, 64, 64, 4, 3), (128, 128, 32, 8, 3), (128, 128, 64, 8, 3), (64, 256, 32, 8, 3),
                             (128, 256, 32, 8, 3), (256, 128, 32, 8, 3)]:
        out.append(triton.Config(dict(BM=bm, BN=bn, BK=bk), num_warps=w, num_stages=s))
    return out


@triton.autotune(configs=_cfgs(), key=["M", "N", "K"])
@triton.jit
def _mm_xwt(X, P, Y, alpha, M, N, K, sxm, sym, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[M, N] = X[M, K] @ W[N, K]^T ; W packed along K: P[N, K/4]
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K4 = K // 4
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * sxm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.)
        b = tl.load(P + rn[None, :] * K4 + (rk[:, None] // 4), mask=(rn[None, :] < N) & (rk[:, None] < K), other=0)
        w = (((b >> ((rk[:, None] % 4) * 2).to(tl.uint8)) & 3).to(tl.float32) - 1.5).to(tl.bfloat16)  # (BK, BN)
        acc = tl.dot(x, w, acc)
    tl.store(Y + rm[:, None] * sym + rn[None, :], (acc * alpha).to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.autotune(configs=_cfgs(), key=["M", "N", "K"])
@triton.jit
def _mm_xw(D, P, Y, alpha, M, N, K, sdm, sym, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y[M, N] = D[M, K] @ W[K, N] ; W packed along N: P[K, N/4]
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    N4 = N // 4
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        d = tl.load(D + rm[:, None] * sdm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.)
        b = tl.load(P + rk[:, None] * N4 + (rn[None, :] // 4), mask=(rk[:, None] < K) & (rn[None, :] < N), other=0)
        w = (((b >> ((rn[None, :] % 4) * 2).to(tl.uint8)) & 3).to(tl.float32) - 1.5).to(tl.bfloat16)  # (BK, BN)
        acc = tl.dot(d, w, acc)
    tl.store(Y + rm[:, None] * sym + rn[None, :], (acc * alpha).to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _rr_update(P, G, NORM, CNT, nbytes, n4, inv_sqrt_mn, lr, useed, tphi, BLOCK: tl.constexpr, SR: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < nbytes
    b = tl.load(P + offs, mask=msk, other=0)
    inv_rms = 1.0 / tl.maximum(tl.load(NORM) * inv_sqrt_mn, 1e-30)
    out = tl.zeros((BLOCK,), dtype=tl.uint8)
    nchg = tl.zeros((BLOCK,), dtype=tl.int32)
    for s in tl.static_range(4):
        c = (b >> (2 * s)) & 3
        idx = offs * 4 + s                                   # flat index row*n + col (n = 4*n4)
        g = tl.load(G + idx, mask=msk, other=0.).to(tl.float32)
        k = c.to(tl.float32) - 1.5
        xn = tl.minimum(tl.maximum(k - lr * g * inv_rms, -1.5), 1.5)
        y = xn - 0.5
        lo = tl.floor(y)
        if SR:                                               # stochastic rounding: a fresh uniform (useed = per-step seed)
            thr = tl.rand(useed, idx)
        else:                                                # rotation rounding: fixed u0 rotated by t*phi
            thr = tl.rand(useed, idx) + tphi
            thr = thr - tl.floor(thr)
        xq = tl.minimum(tl.maximum(lo + (thr < (y - lo)).to(tl.float32) + 0.5, -1.5), 1.5)
        cn = (xq + 1.5 + 0.25).to(tl.uint8)                  # xq is a half-integer; +0.25 guards the cast
        nchg += (cn != c).to(tl.int32)
        out = out | (cn << (2 * s))
    tl.store(P + offs, out, mask=msk)
    tl.atomic_add(CNT, tl.sum(tl.where(msk, nchg, 0), axis=0))


@triton.jit
def _rand_fill(U, n, useed, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(U + offs, tl.rand(useed, offs), mask=offs < n)


def mm_xwt(x, p, alpha):
    M, K = x.shape
    N = p.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    grid = lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))
    _mm_xwt[grid](x, p, y, alpha, M, N, K, x.stride(0), y.stride(0))
    return y


def mm_xw(dy, p, alpha):
    M, K = dy.shape
    N = p.shape[1] * 4
    y = torch.empty(M, N, device=dy.device, dtype=torch.bfloat16)
    grid = lambda m: (triton.cdiv(M, m["BM"]), triton.cdiv(N, m["BN"]))
    _mm_xw[grid](dy, p, y, alpha, M, N, K, dy.stride(0), y.stride(0))
    return y


def sr_seed(useed, t):
    """Per-step seed of packed SR's uniforms (a different stream every step and every matrix)."""
    return (int(useed) * 1000003 + 7919 * int(t) + 1) & 0x7FFFFFFF


def rr_update(p, gw, lr, useed, t, cnt, sr=False):
    """p (m, n/4) uint8 updated in place; gw (m, n) contiguous (bf16 or fp32); cnt: int32 counter (+= codes changed).
    sr=True: stochastic rounding (threshold tl.rand(sr_seed(useed, t), index)) instead of rotation rounding."""
    m, n4 = p.shape
    norm = torch.linalg.vector_norm(gw, dtype=torch.float32)
    nbytes = m * n4
    BLOCK = 1024
    seed = sr_seed(useed, t) if sr else int(useed) & 0x7FFFFFFF
    _rr_update[(triton.cdiv(nbytes, BLOCK),)](p, gw, norm, cnt, nbytes, n4, (m * n4 * 4) ** -0.5, float(lr),
                                              seed, (t * PHI) % 1.0, BLOCK=BLOCK, SR=bool(sr))


def rand_u0(shape, useed, device):
    """The u0 the Triton update uses (for the torch reference)."""
    n = shape[0] * shape[1]
    u = torch.empty(n, device=device, dtype=torch.float32)
    _rand_fill[(triton.cdiv(n, 1024),)](u, n, int(useed) & 0x7FFFFFFF, BLOCK=1024)
    return u.view(shape)


@triton.jit
def _unpack(P, W, nbytes, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < nbytes
    b = tl.load(P + offs, mask=msk, other=0)
    for s in tl.static_range(4):
        w = (((b >> (2 * s)) & 3).to(tl.float32) - 1.5) * alpha
        tl.store(W + offs * 4 + s, w.to(tl.bfloat16), mask=msk)


def unpack_bf16(p, alpha):
    """bf16 W (m, n) = alpha*(code-1.5) in one kernel (for the cuBLAS path on large token counts)."""
    m, n4 = p.shape
    w = torch.empty(m, n4 * 4, device=p.device, dtype=torch.bfloat16)
    _unpack[(triton.cdiv(m * n4, 1024),)](p, w, m * n4, alpha, BLOCK=1024)
    return w


_CHOICE = {}


def _pick(kind, a, p, alpha):
    """Per (kind, shape): time fused 2-bit matmul vs unpack+cuBLAS once, then always use the faster one."""
    key = (kind, a.shape[0], tuple(p.shape))
    if key not in _CHOICE:
        fused = (lambda: mm_xwt(a, p, alpha)) if kind == "xwt" else (lambda: mm_xw(a, p, alpha))
        cub = (lambda: a @ unpack_bf16(p, alpha).T) if kind == "xwt" else (lambda: a @ unpack_bf16(p, alpha))
        ts = []
        for f in (fused, cub):
            for _ in range(2):
                f()                                           # warm-up (and autotune for the fused kernel)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(5):
                f()
            e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        _CHOICE[key] = "fused" if ts[0] <= ts[1] else "cublas"
    return _CHOICE[key]


def linear_xwt(x, p, alpha):
    """y = x @ W^T, faster of the two paths for this shape."""
    return mm_xwt(x, p, alpha) if _pick("xwt", x, p, alpha) == "fused" else x @ unpack_bf16(p, alpha).T


def linear_xw(dy, p, alpha):
    """dx = dy @ W, faster of the two paths for this shape."""
    return mm_xw(dy, p, alpha) if _pick("xw", dy, p, alpha) == "fused" else dy @ unpack_bf16(p, alpha)


@triton.jit
def _lean_weight(X, W, n, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < n
    x = tl.load(X + offs, mask=msk, other=0.)
    k = tl.minimum(tl.maximum(libdevice.rint(x - 0.5) + 0.5, -1.5), 1.5)   # = (torch.round(X - .5) + .5).clamp
    tl.store(W + offs, (k * alpha).to(tl.bfloat16), mask=msk)


def lean_weight(X, alpha):
    """bf16 deployed weight of an Adam QAT shadow X (fp32, grid levels) in one kernel (FastLeanMat)."""
    w = torch.empty(X.shape, device=X.device, dtype=torch.bfloat16)
    n = X.numel()
    _lean_weight[(triton.cdiv(n, 1024),)](X, w, n, float(alpha), BLOCK=1024)
    return w
