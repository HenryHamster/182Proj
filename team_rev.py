"""Post-review methods (docs/PLAN_review_response.md, 2026-12-02). Import last (after team_gpf); registers, without
changing any existing method:

  adam_rr / muon_rr          fixed per-matrix 2-bit grid (as dqt / muon_sr), Adam (FP moments) or Muon (FP momentum)
                             step, ROTATION rounding instead of stochastic rounding: round x up iff frac(x - off) >
                             frac(u0 + t*phi), u0 regenerated per entry from a per-matrix seed (as srq_rot).
                             State: adam_rr 2 + 64, muon_rr 2 + 32 bits/weight.
  adam_cb@gG_<rnd>, muon_cb@gG_<rnd>   (G in 32, 256; rnd in near, rot)
                             learned group codebook {-a,-b,b,a} per G weights (GPEF format), step direction from Adam
                             (FP moments of the weight gradient) or Muon (msign of the Nesterov momentum), scaled to unit
                             RMS per matrix and applied in units of each group's a (as GPEF's lr); then GPEF's two
                             least-squares codebook / nearest-symbol passes; rnd=rot replaces the final symbols by
                             rotation rounding between the bracketing levels (as gpef_rot@e0).
                             State: 2 + 64/G + (64 Adam | 32 Muon) bits/weight.
  gpef@e0_clC, gpef@e0g256_clC   GPEF@e0 (G=32) / gpef@e0g256 with the g/rms clamp at C instead of 4 (C=inf: none).
  adam8_qat                  adam_qat (FP32 shadow, Adam) with both moments stored in 8 bits: blockwise (256 entries of
                             the flattened matrix) absmax-scaled logarithmic codes, |x|/absmax = 2^(-i/8); m signed
                             (i = 0..126, sign bit, 0 for |x| below the smallest level), v unsigned (i = 0..254) and a
                             nonzero v never rounds to 0 (clamped to the smallest level). 32 + 16 + 2*32/256 b/w.
Also adds preset match49 (FP model whose bf16 deployed bytes match the 2-bit 49.2M model; d=288, 6 layers, 49.2M
tokens per step budget: ctx 512, 30k steps).
"""
import math
import re
import torch
import qtrain as Q
import team_ext as T

PHI = (5 ** .5 - 1) / 2
_COUNT = [0]
_FIX = re.compile(r"^(adam|muon)_rr$")
_CB = re.compile(r"^(adam|muon)_cb@g(32|256)_(near|rot)$")
_CL = re.compile(r"^gpef@e0(g256)?_cl(\d+|inf)$")
_A8 = "adam8_qat"

Q.PRESETS["match49"] = dict(d=288, layers=6, heads=6, ctx=512, batch=64, micro=64, steps=30000, fp_lr=1e-3)


def _rot_u(shape, useed, t, device):
    g = torch.Generator(device=device); g.manual_seed(useed)
    return torch.frac(torch.rand(shape, generator=g, device=device) + (t * PHI) % 1.0)


def _new_useed(base):
    u = base + _COUNT[0]; _COUNT[0] += 1
    return u


class FixedRR(T.Q._QMatOrig):
    """dqt / muon_sr with rotation rounding."""

    def __init__(self, W0, method, gen, bits="2"):
        self.kind = _FIX.match(method).group(1)
        super().__init__(W0, "dqt" if self.kind == "adam" else "muon_sr", gen, bits)
        self.method = method
        self.useed = _new_useed(3000003)

    def _sr(self, x, off=None):                    # used by the harness step for rnd == "sr"
        o = self.off if off is None else off
        y = x - o
        lo = torch.floor(y)
        return lo + (_rot_u(x.shape, self.useed, self.t, x.device) < (y - lo)).float() + o


class CodebookDir(T.GroupMat):
    """Adam / Muon direction on GPEF's learned group codebooks."""

    def __init__(self, W0, method, gen, bits="2"):
        m = _CB.match(method)
        self.kind, self.G, self.rnd = m.group(1), int(m.group(2)), m.group(3)
        super().__init__(W0, method, gen, bits)
        if self.G != 32:                                       # regroup as team_grp does
            ng = self.k.numel() // self.G
            self.k = self.k.reshape(ng, self.G)
            self.a = torch.full((ng,), 1.5 * self.alpha, device=W0.device)
            self.b = torch.full((ng,), 0.5 * self.alpha, device=W0.device)
            s = torch.full_like(self.a, self.span)
            self.bounds = (s / 4, torch.zeros_like(s), s * 1e-6, s * 4)
            with torch.no_grad():
                self.w.copy_(self._deq())
        self.M = torch.zeros(self.m, self.n, device=W0.device)
        self.V = torch.zeros(self.m, self.n, device=W0.device) if self.kind == "adam" else None
        self.useed = _new_useed(4000003)

    def state(self):
        return {k: getattr(self, k) for k in ("k", "K", "a", "b", "M", "V", "t", "chg_sum", "chg_n")}

    load = T.GPEF.load

    @torch.no_grad()
    def step(self, lr):
        G = self.w.grad.float() * self.alpha
        self.w.grad = None
        self.t += 1
        if self.kind == "adam":
            b1, b2 = .9, .999
            self.M.mul_(b1).add_(G, alpha=1 - b1)
            self.V.mul_(b2).addcmul_(G, G, value=1 - b2)
            D = (self.M / (1 - b1 ** self.t)) / ((self.V / (1 - b2 ** self.t)).sqrt() + 1e-8 * self.alpha)
        else:
            self.M.mul_(0.95).add_(G)
            D = Q.msign(G + 0.95 * self.M)
        D = Q.unit_rms(D).reshape(-1, self.G)
        x = T.decode(self.k, self.a, self.b) - (lr * self.a[:, None]) * D
        a, b, kk = self.a, self.b, self.k
        for _ in range(2):
            a, b = T.fit_for_symbols(x, kk, a, b, self.bounds)
            kk = T.nearest(x, a, b)
        if self.rnd == "rot":
            aa, bb = a[:, None], b[:, None]
            xc = torch.maximum(torch.minimum(x, aa), -aa)
            j = (xc >= -bb).long() + (xc >= bb).long()
            lo = torch.where(j == 0, -aa, torch.where(j == 1, -bb, bb))
            hi = torch.where(j == 0, -bb, torch.where(j == 1, bb, aa))
            p = ((xc - lo) / (hi - lo).clamp_min(1e-20)).clamp(0, 1)
            kk = (j + (_rot_u(x.shape, self.useed, self.t, x.device) < p).long()).to(torch.uint8)
        self.a, self.b = a, b
        self._set(kk)


class GPEFClamp(T.GPEF):
    """gpef@e0 (G=32) or gpef@e0g256 with a different g/rms clamp."""

    def __init__(self, W0, method, gen, bits="2"):
        m = _CL.match(method)
        self.G = 256 if m.group(1) else 32
        self.clampv = math.inf if m.group(2) == "inf" else float(m.group(2))
        super().__init__(W0, "gpef@e0", gen, bits)
        self.method = method
        if self.G != 32:
            ng = self.k.numel() // self.G
            self.k = self.k.reshape(ng, self.G)
            self.a = torch.full((ng,), 1.5 * self.alpha, device=W0.device)
            self.b = torch.full((ng,), 0.5 * self.alpha, device=W0.device)
            s = torch.full_like(self.a, self.span)
            self.bounds = (s / 4, torch.zeros_like(s), s * 1e-6, s * 4)
            self.err = torch.zeros(self.k.shape, dtype=torch.int8, device=W0.device)
            with torch.no_grad():
                self.w.copy_(self._deq())

    @torch.no_grad()
    def step(self, lr):                                         # = GPEF.step with E=0 and clamp C
        g = self.w.grad.float().reshape(-1, self.G)
        self.w.grad = None
        self.t += 1
        rms = (g.square().mean(1, keepdim=True) + 1e-12).sqrt()
        z = g / rms
        if math.isfinite(self.clampv):
            z = z.clamp(-self.clampv, self.clampv)
        x = T.decode(self.k, self.a, self.b) - (lr * self.a[:, None]) * z
        a, b, kk = self.a, self.b, self.k
        for _ in range(2):
            a, b = T.fit_for_symbols(x, kk, a, b, self.bounds)
            kk = T.nearest(x, a, b)
        self.a, self.b = a, b
        self._set(kk)


def q8_log(X, signed, block=256):
    """Blockwise absmax-scaled 8-bit logarithmic quantization (see module doc). Returns the dequantized tensor."""
    shp = X.shape
    Y = X.reshape(-1, block)
    s = Y.abs().amax(1, keepdim=True).clamp_min(1e-38)
    r = (Y.abs() / s).clamp_min(1e-38)
    imax = 126 if signed else 254
    i = torch.round(-8 * torch.log2(r))
    zero = (Y == 0) | (i > imax) if signed else (Y == 0)
    v = torch.pow(2.0, -i.clamp(0, imax) / 8) * s
    v = torch.where(zero, torch.zeros_like(v), v)
    return (torch.sign(Y) * v if signed else v).reshape(shp)


class Adam8QAT(T.Q._QMatOrig):
    def __init__(self, W0, method, gen, bits="2"):
        super().__init__(W0, "adam_qat", gen, bits)
        self.method = method
        assert self.K.numel() % 256 == 0

    @torch.no_grad()
    def step(self, lr):                                         # = harness adam_qat step, moments stored in 8 bits
        G = self.w.grad.float() * self.alpha
        self.w.grad = None
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8 * self.alpha
        self.M = q8_log(self.M.mul(b1).add(G, alpha=1 - b1), True)
        self.V = q8_log(self.V.mul(b2).addcmul(G, G, value=1 - b2), False)
        D = (self.M / (1 - b1 ** self.t)) / ((self.V / (1 - b2 ** self.t)).sqrt() + eps)
        S = -lr * D
        Kold = self.K
        L = (self.K + self.e + S).clamp(self.qmin - 0.5, self.qmax + 0.5)
        Kn = self._clip(self._round(L))
        self.e = L - Kn
        self.chg_sum = self.chg_sum + (Kn != Kold).float().mean()
        self.chg_n += 1
        self.K = Kn
        self.w.copy_(self.alpha * self.K)


def _factory(W0, method, gen, bits="2"):
    if _FIX.match(method):
        return FixedRR(W0, method, gen, bits)
    if _CB.match(method):
        return CodebookDir(W0, method, gen, bits)
    if _CL.match(method):
        return GPEFClamp(W0, method, gen, bits)
    if method == _A8:
        return Adam8QAT(W0, method, gen, bits)
    return _prev_factory(W0, method, gen, bits)


def _state_bits(method, n_in, bits="2"):
    if _FIX.match(method):
        return 2.0 + (64.0 if method.startswith("adam") else 32.0)
    m = _CB.match(method)
    if m:
        return 2.0 + 64.0 / int(m.group(2)) + (64.0 if m.group(1) == "adam" else 32.0)
    m = _CL.match(method)
    if m:
        return 2.0 + 64.0 / (256 if m.group(1) else 32)
    if method == _A8:
        return 2.0 + 32.0 + 16.0 + 64.0 / 256
    return _prev_bits(method, n_in, bits)


_prev_factory, _prev_bits = Q.QMat, Q.state_bits_per_weight
Q.QMat = _factory
Q.state_bits_per_weight = _state_bits
