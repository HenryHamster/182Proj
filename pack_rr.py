"""Packed 2-bit rotation rounding (RR, = srq_rot@b0) with real memory: the deployable implementation behind the
simulated harness method (docs/PLAN_review_response.md item 10; Henry 2026-12-02 "Yes, start it").

What is stored per quantized weight across steps: 2 bits (4 codes per uint8). Nothing else -- no FP32 weight, no
gradient buffer, no optimizer state. One FP32 scale alpha per matrix and one integer seed per matrix (u0 is regenerated
from it every step, as in srq_ext).

How a step works (identical math to srq_rot@b0 in srq_ext.py):
  forward   each PackedLinear unpacks its codes to a bf16 matrix (alpha * K, K in {-1.5,-0.5,0.5,1.5}) only for its
            own matmul, then frees it; only the bf16 input activation is saved for backward.
  backward  unpack again, dX = dY W; dW = dY^T X (bf16 matmul, as autocast does); then immediately the RR update
            x~ = clip(K - lr * dW / rms(dW), -1.5, 1.5), round up iff frac(x~ - 0.5) > frac(u0 + t*phi);
            repack; dW is freed. Every matrix's dX is computed before its own update, and no matrix is used again
            in the same step after its update, so all gradients see the old weights exactly as in the harness.
Transient memory: one matrix's bf16 weight, FP32 dW and FP32 thresholds at a time.
Embeddings, LayerNorms and the output head stay FP32 with AdamW (identical to every harness method).

Two implementations of that step (method names):
  packed_rr      plain torch ops (unpack to bf16, cuBLAS, elementwise update); u0 from torch.Generator, so codes
                 match the simulated harness bit for bit at step 1.
  packed_rr_tri  Triton kernels (pack_kernels.py): matmuls read the 2-bit codes directly (no bf16 W), and the whole
                 RR update is one fused pass over p and dW. u0 comes from tl.rand(useed, index), a different but
                 equally fixed per-weight stream, so it matches the harness in law, not bit for bit
                 (test_pack_kernels.py checks the kernels bit-exactly against a torch reference on the same u0).

usage (laptop or any CUDA GPU):
  python pack_rr.py check   [--steps 200]         packed vs simulated srq_rot@b0 on identical batches: codes and loss
  python pack_rr.py memory  --preset 50M --batch 64 [--micro M]   peak / persistent memory per method
  python pack_rr.py speed   --preset 10M --batches 1,4,16,64      step time per method and batch size
Data: --data DIR with train.bin (uint8 bytes); default: the repo's own source files as a stand-in byte stream (loss
values are then meaningless; memory and speed don't depend on the text)."""
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)
PHI = (5 ** .5 - 1) / 2
PACKED = {"packed_rr": "torch", "packed_rr_tri": "triton",   # method -> implementation of the same RR step
          "adam_qat_lean": "lean_adam", "adam8_qat_lean": "lean_adam8",   # real-storage QAT baselines (LeanMat)
          "packed_sr_tri": "triton_sr",                       # packed SR (= srq_sr@b0 in law; Henry 2026-12-08)
          "adam_qat_fast": "fast_adam", "adam8_qat_bnb": "fast_adam8bnb"}   # optimized baselines (FastLeanMat)
REF = {"packed_rr": "srq_rot@b0", "packed_rr_tri": "srq_rot@b0", "adam_qat_lean": "adam_qat", "adam8_qat_lean": "adam8_qat",
       "packed_sr_tri": "srq_sr@b0", "adam_qat_fast": "adam_qat", "adam8_qat_bnb": "adam8_qat"}
# Packed GPEF (PackedGPEFMat; Henry 2026-12-08): pgpef@eEgG (torch, bit-exact vs the harness) / pgpef_tri@eEgG (Triton)
for _E, _G, _ref in ((0, 256, "gpef@e0g256"), (0, 32, "gpef@e0"), (4, 32, "gpef@e4"), (8, 32, "gpef@e8")):
    for _pre, _impl in (("pgpef", "gpef_torch"), ("pgpef_tri", "gpef_triton")):
        PACKED[f"{_pre}@e{_E}g{_G}"] = _impl
        REF[f"{_pre}@e{_E}g{_G}"] = _ref
try:
    import pack_kernels as PK                                 # Triton kernels (optional; needed for packed_rr_tri)
    import pack_gpef_kernels as PGK                           # Triton kernels for pgpef_tri
except ImportError:
    PK = PGK = None
SHIFTS = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)


def pack(c):
    """c: (m, n) uint8 codes in 0..3 -> (m, n/4) uint8."""
    m, n = c.shape
    c = c.reshape(m, n // 4, 4)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def unpack(p):
    m, n4 = p.shape
    return ((p[..., None] >> SHIFTS.to(p.device)) & 3).reshape(m, n4 * 4)


class PackedMat:
    def __init__(self, K, alpha, useed, impl="torch"):
        self.m, self.n = K.shape
        self.p = pack((K + 1.5).round().to(torch.uint8)).contiguous()
        self.alpha, self.useed, self.t, self.impl = float(alpha), useed, 0, impl
        self.lr, self.chg_n = 0.0, 0
        self.cnt = torch.zeros((), dtype=torch.int32, device=K.device)   # codes changed, summed on GPU (no sync)

    def change_rate(self):
        return float(self.cnt) / max(1, self.chg_n * self.m * self.n)

    def weight(self, dtype=torch.bfloat16):
        return ((unpack(self.p).to(dtype) - 1.5) * self.alpha).to(dtype)

    def codes(self):
        return unpack(self.p).float() - 1.5

    @torch.no_grad()
    def update(self, gw):
        """gw: FP32 dL/dW (m, n). srq_rot@b0 step with self.lr."""
        K = self.codes()
        xn = (K - self.lr * gw / gw.square().mean().sqrt().clamp_min(1e-30)).clamp(-1.5, 1.5)
        del gw
        y = xn - 0.5
        lo = torch.floor(y)
        g = torch.Generator(device=K.device); g.manual_seed(self.useed)
        thr = torch.frac(torch.rand(K.shape, generator=g, device=K.device) + (self.t * PHI) % 1.0)
        xq = ((lo + (thr < (y - lo)).float()) + 0.5).clamp(-1.5, 1.5)
        del thr, y, lo, xn
        Kn = (torch.floor(xq - 0.5 + .5) + 0.5).clamp(-1.5, 1.5)
        self.cnt += (Kn != K).sum().to(torch.int32)
        self.chg_n += 1
        self.p = pack((Kn + 1.5).to(torch.uint8))
        self.t += 1


def q8_encode(X, signed, block=256):
    """team_rev.q8_log stored for real: uint8 codes (i = 0..126 + sign bit 128 for m; 0..254 for v; 255 / 127 = zero)
    and one fp32 absmax per block of 256. q8_decode(q8_encode(X)) == team_rev.q8_log(X) exactly."""
    Y = X.reshape(-1, block)
    s = Y.abs().amax(1, keepdim=True).clamp_min(1e-38)
    r = (Y.abs() / s).clamp_min(1e-38)
    imax = 126 if signed else 254
    i = torch.round(-8 * torch.log2(r))
    zero = (Y == 0) | (i > imax) if signed else (Y == 0)
    c = torch.where(zero, torch.full_like(i, imax + 1), i.clamp(0, imax)).to(torch.uint8)
    if signed:
        c = c | ((Y < 0).to(torch.uint8) << 7)
    return c, s


def q8_decode(c, s, signed, shape):
    imax = 126 if signed else 254
    i = (c & 127) if signed else c
    v = torch.pow(2.0, -i.float().clamp(max=imax) / 8) * s
    v = torch.where(i == imax + 1, torch.zeros_like(v), v)
    if signed:
        v = torch.where((c >> 7).bool(), -v, v)
    return v.reshape(shape)


class LeanMat:
    """Adam QAT as a real implementation would store it (harness adam_qat / adam8_qat math, same init): only the FP32
    shadow X = K + e in grid levels, and Adam's moments (fp32, or 8-bit codes + one fp32 scale per 256 for adam8).
    The deployed codes clip(round(X)) and the bf16 weight are recomputed per matmul. State: 12 or ~6.03 bytes/weight."""

    def __init__(self, K, alpha, kind):
        self.m, self.n = K.shape
        self.alpha, self.kind, self.impl, self.lr, self.t = float(alpha), kind, "lean", 0.0, 0
        self.X = K.float().clone()
        if kind == "adam8":
            self.Mc, self.Ms = q8_encode(torch.zeros_like(self.X), True)
            self.Vc, self.Vs = q8_encode(torch.zeros_like(self.X), False)
        else:
            self.M, self.V = torch.zeros_like(self.X), torch.zeros_like(self.X)

    def codes(self):
        return (torch.round(self.X - 0.5) + 0.5).clamp(-1.5, 1.5)

    def weight(self, dtype=torch.bfloat16):
        return (self.codes() * self.alpha).to(dtype)

    @torch.no_grad()
    def update(self, gw):
        G = gw * self.alpha
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8 * self.alpha
        if self.kind == "adam8":
            sh = self.X.shape
            M = q8_decode(self.Mc, self.Ms, True, sh).mul_(b1).add_(G, alpha=1 - b1)
            V = q8_decode(self.Vc, self.Vs, False, sh).mul_(b2).addcmul_(G, G, value=1 - b2)
            self.Mc, self.Ms = q8_encode(M, True)
            self.Vc, self.Vs = q8_encode(V, False)
            M, V = q8_decode(self.Mc, self.Ms, True, sh), q8_decode(self.Vc, self.Vs, False, sh)
        else:
            M = self.M.mul_(b1).add_(G, alpha=1 - b1)
            V = self.V.mul_(b2).addcmul_(G, G, value=1 - b2)
        D = (M / (1 - b1 ** self.t)) / ((V / (1 - b2 ** self.t)).sqrt() + eps)
        self.X = (self.X - self.lr * D).clamp(-2.0, 2.0)


class FastLeanMat:
    """Adam QAT baselines with optimized kernels (review 2026-12-08: the LeanMat baseline was slowed by eager code):
    the deployed bf16 weight comes from one Triton kernel (pack_kernels.lean_weight); the gradient stays bf16 until the update.
      fast_adam      FP32 shadow + fp32 moments, update by torch's fused Adam kernel (torch._fused_adam_), then clamp.
                     Same math as adam_qat (bias-corrected Adam on G = alpha * dW, eps = 1e-8 alpha, X clamped to +-2).
      fast_adam8bnb  FP32 shadow + bitsandbytes Adam8bit (blockwise dynamic 8-bit moments; bnb's own quantizer,
                     not team_rev's q8_log), one optimizer per matrix. State ~6 bytes/weight."""

    def __init__(self, K, alpha, kind):
        self.m, self.n = K.shape
        self.alpha, self.kind, self.impl, self.lr, self.t = float(alpha), kind, "lean", 0.0, 0
        self.X = torch.nn.Parameter(K.float().clone(), requires_grad=False)
        if kind == "adam8bnb":
            import bitsandbytes as bnb
            self.opt = bnb.optim.Adam8bit([self.X], lr=1.0, betas=(0.9, 0.999), eps=1e-8 * self.alpha, weight_decay=0.0)
        else:
            self.M, self.V = torch.zeros_like(self.X), torch.zeros_like(self.X)
            self.step_t = torch.zeros((), dtype=torch.float32, device=K.device)

    def codes(self):
        return (torch.round(self.X.detach() - 0.5) + 0.5).clamp(-1.5, 1.5)

    def weight(self, dtype=torch.bfloat16):
        return PK.lean_weight(self.X.detach(), self.alpha)

    @torch.no_grad()
    def update(self, gw):
        G = gw.float().mul_(self.alpha)
        del gw
        self.t += 1
        if self.kind == "adam8bnb":
            self.X.grad = G
            for g in self.opt.param_groups:
                g["lr"] = self.lr
            self.opt.step()
            self.X.grad = None
        else:
            self.step_t += 1                                  # _fused_adam_ does not advance the step itself
            torch._fused_adam_([self.X.data], [G], [self.M], [self.V], [], [self.step_t], lr=self.lr, beta1=0.9,
                               beta2=0.999, weight_decay=0.0, eps=1e-8 * self.alpha, amsgrad=False, maximize=False)
        self.X.data.clamp_(-2.0, 2.0)


class PackedGPEFMat:
    """team_ext GPEF (gpef@eE, G=32) / team_grp gpef@e0gG stored for real: 2-bit symbols packed 4 per byte, fp32
    codebook (a, b) per group of G flattened entries, E-bit error (E=4: two per byte; E=8: int8). The harness's
    per-group bounds tensors are recomputed from the per-matrix span (they are the same scalar in every group).
    State bytes/weight: 0.25 + 8/G + E/8.  impl gpef_torch: team_ext's own functions (bit-exact vs harness);
    gpef_triton: pack_gpef_kernels (fused matmuls and one fused update pass)."""

    def __init__(self, q, impl):
        import team_ext as T
        self.T, self.impl = T, impl
        self.m, self.n = q.m, q.n
        self.G = q.k.shape[1]
        self.E = getattr(q, "E", 0)
        self.levels = (1 << (self.E - 1)) - 1 if self.E else 0
        self.span = float(q.span)
        self.p = pack(q.k.reshape(self.m, self.n)).contiguous()
        self.a, self.b = q.a.clone().contiguous(), q.b.clone().contiguous()
        self.err = self._enc(q.err) if self.E else None
        self.lr, self.t, self.chg_n = 0.0, 0, 0
        self.cnt = torch.zeros((), dtype=torch.int32, device=q.a.device)

    def _enc(self, e):                                        # int8 (ng, G) -> stored form
        e = e.reshape(-1)
        if self.E == 4:
            u = (e.to(torch.int16) + 8).to(torch.uint8).reshape(-1, 2)
            return (u[:, 0] | (u[:, 1] << 4)).contiguous()
        return e.clone().contiguous()

    def _dec(self):                                           # stored form -> int8 (ng, G)
        if self.E == 4:
            u = torch.stack((self.err & 15, self.err >> 4), 1).reshape(-1)
            return (u.to(torch.int16) - 8).to(torch.int8).reshape(-1, self.G)
        return self.err.reshape(-1, self.G)

    def symbols(self):
        return unpack(self.p).reshape(-1, self.G)

    def change_rate(self):
        return float(self.cnt) / max(1, self.chg_n * self.m * self.n)

    def weight(self, dtype=torch.bfloat16):
        return self.T.decode(self.symbols(), self.a, self.b).reshape(self.m, self.n).to(dtype)

    def codes(self):                                          # for check(): compare symbols with the harness's k
        return self.symbols()

    @torch.no_grad()
    def update(self, gw):
        """team_ext.GPEF.step, line for line, on the unpacked state (gw: dL/dW (m, n))."""
        T = self.T
        self.t += 1
        g = gw.float().reshape(-1, self.G)
        del gw
        k = self.symbols()
        rms = (g.square().mean(1, keepdim=True) + 1e-12).sqrt()
        x = T.decode(k, self.a, self.b) - (self.lr * self.a[:, None]) * (g / rms).clamp(-4, 4)
        del g, rms
        if self.E:
            x = x + self._dec().float() * (self.span / self.levels)
        s = torch.full_like(self.a, self.span)
        bounds = (s / 4, torch.zeros_like(s), s * 1e-6, s * 4)
        a, b, kk = self.a, self.b, k
        for _ in range(2):
            a, b = T.fit_for_symbols(x, kk, a, b, bounds)
            kk = T.nearest(x, a, b)
        if self.E:
            e = torch.round(((x - T.decode(kk, a, b)) / self.span * self.levels)
                            .clamp(-self.levels, self.levels)).to(torch.int8)
            self.err = self._enc(e)
        self.cnt += (kk != k).sum().to(torch.int32)
        self.chg_n += 1
        self.a, self.b = a.contiguous(), b.contiguous()
        self.p = pack(kk.reshape(self.m, self.n)).contiguous()


class PackedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dummy, pm):
        xb = x.to(torch.bfloat16)
        ctx.save_for_backward(xb)
        ctx.pm = pm
        if pm.impl in ("triton", "triton_sr"):               # fused 2-bit matmul: W is never materialized
            return PK.linear_xwt(xb.reshape(-1, pm.n).contiguous(), pm.p, pm.alpha).view(*x.shape[:-1], pm.m)
        if pm.impl == "gpef_triton":
            return PGK.linear_xwt(xb.reshape(-1, pm.n).contiguous(), pm.p, pm.a, pm.b, pm.G).view(*x.shape[:-1], pm.m)
        return F.linear(xb, pm.weight())

    @staticmethod
    def backward(ctx, dy):
        (xb,) = ctx.saved_tensors
        pm = ctx.pm
        dy = dy.to(torch.bfloat16)
        if pm.impl in ("triton", "triton_sr"):
            d2 = dy.reshape(-1, pm.m).contiguous()
            dx = PK.linear_xw(d2, pm.p, pm.alpha).view(*dy.shape[:-1], pm.n)
            gw = d2.T @ xb.reshape(-1, pm.n)                  # bf16 (m, n), as autocast's matmul gives
            PK.rr_update(pm.p, gw, pm.lr, pm.useed, pm.t, pm.cnt, sr=pm.impl == "triton_sr")   # one fused pass, in place
            pm.t += 1
            pm.chg_n += 1
            return dx, None, None
        if pm.impl == "gpef_triton":
            d2 = dy.reshape(-1, pm.m).contiguous()
            dx = PGK.linear_xw(d2, pm.p, pm.a, pm.b, pm.G).view(*dy.shape[:-1], pm.n)
            gw = d2.T @ xb.reshape(-1, pm.n)                  # bf16 (m, n)
            PGK.gpef_update(pm.p, pm.a, pm.b, pm.err, gw, pm.cnt, pm.lr, pm.span, pm.E, pm.G)   # in place
            pm.t += 1
            pm.chg_n += 1
            return dx, None, None
        Wb = pm.weight()
        dx = dy @ Wb
        del Wb
        gw = dy.reshape(-1, pm.m).T @ xb.reshape(-1, pm.n)
        if not isinstance(pm, FastLeanMat):
            gw = gw.float()
        pm.update(gw)                                         # PackedMat (RR) or LeanMat (Adam QAT) step
        return dx, None, None


class PackedGPT:
    """Same architecture and forward as qtrain.QGPT; quantized matrices are PackedMat."""

    def __init__(self, P, mats, d, layers, heads):
        self.P, self.M, self.d, self.L, self.H = P, mats, d, layers, heads
        self._dummy = torch.zeros((), requires_grad=True, device=next(iter(P.values())).device)
        self.ckpt = False                                     # per-block activation checkpointing (pack_rr --ckpt)

    def lin(self, h, name):
        return PackedLinearFn.apply(h, self._dummy, self.M[name])

    def block(self, x, l):
        P, d, H = self.P, self.d, self.H
        B, T, _ = x.shape
        h = F.layer_norm(x, (d,), P[f"ln1w{l}"], P[f"ln1b{l}"])
        q, k, v = self.lin(h, f"qkv{l}").view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.lin(y.transpose(1, 2).reshape(B, T, d), f"o{l}")
        h = F.layer_norm(x, (d,), P[f"ln2w{l}"], P[f"ln2b{l}"])
        return x + self.lin(F.gelu(self.lin(h, f"fc{l}")), f"pr{l}")

    def forward(self, idx):
        P, d = self.P, self.d
        B, T = idx.shape
        x = P["tok"][idx] + P["pos"][:T]
        for l in range(self.L):
            # Checkpointing recomputes block l's forward when backward reaches it, i.e. before any of block l's
            # matrices is updated (each matrix updates inside its own backward), so gradients are unchanged.
            if self.ckpt and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(self.block, x, l, use_reentrant=False)
            else:
                x = self.block(x, l)
        x = F.layer_norm(x, (d,), P["lnf_w"], P["lnf_b"])
        return F.linear(x, P["head"])


def harness():
    import qtrain as Q
    import srq_ext  # noqa: F401  registers srq_rot@b0
    import team_ext  # noqa: F401  registers adamw_ste, gpef
    import team_grp  # noqa: F401  registers gpef@e0gG
    try:
        import team_rev  # noqa: F401  registers adam8_qat (8-bit Adam states, reviewer baseline)
    except ImportError:
        pass
    return Q


def build(method, preset, seed, device, vocab=256):
    """Harness model (QGPT) for any method; for 'packed_rr' the same init converted to PackedGPT."""
    Q = harness()
    import srq_ext
    srq_ext._COUNT[0] = 0                                     # same u0 seeds in every build (as in a fresh process)
    srq_ext._REG.clear()                                      # srq_ext keeps every SRQMat alive through this registry
    cfg = Q.PRESETS[preset]
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 12345)
    packed = method in PACKED
    qm = REF[method] if packed else method
    model = Q.QGPT(vocab, cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], qm, gen, device)
    if not packed:
        return model, cfg
    if PACKED[method].startswith("fast_"):
        mats = {k: FastLeanMat(q.K, q.alpha, PACKED[method][5:]) for k, q in model.Q.items()}
    elif PACKED[method].startswith("lean_"):
        mats = {k: LeanMat(q.K, q.alpha, PACKED[method][5:]) for k, q in model.Q.items()}
    elif PACKED[method].startswith("gpef_"):
        mats = {k: PackedGPEFMat(q, PACKED[method]) for k, q in model.Q.items()}
    else:
        mats = {k: PackedMat(q.K, q.alpha, q.useed, PACKED[method]) for k, q in model.Q.items()}
    P = model.P
    srq_ext._REG.clear()
    del model
    torch.cuda.empty_cache()
    return PackedGPT(P, mats, cfg["d"], cfg["layers"], cfg["heads"]), cfg


def data_stream(path):
    if path:
        return np.memmap(os.path.join(path, "train.bin"), dtype=np.uint8, mode="r")
    b = b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(W, "**", "*.py"), recursive=True)))
    return np.frombuffer(b * max(1, (4 << 20) // len(b)), dtype=np.uint8)


def train_step(model, opt, xb, yb, lr, fp_lr, packed):
    if packed:
        for pm in model.M.values():
            pm.lr = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model.forward(xb)
    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1))
    loss.backward()
    if not packed:
        for q in model.Q.values():
            q.step(lr)
    for g in opt.param_groups:
        g["lr"] = fp_lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def batches(data, batch, ctx, seed, device):
    rng = np.random.default_rng(seed)
    while True:
        ix = rng.integers(0, len(data) - ctx - 1, size=batch)
        x = torch.from_numpy(np.stack([data[i:i + ctx] for i in ix]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + ctx + 1] for i in ix]).astype(np.int64)).to(device)
        yield x, y


def _ref_codes(q):
    """Harness codes in the packed format's terms: K (grid levels) for SRQ/Adam, symbols k (ng, G) for GPEF."""
    return q.k if hasattr(q, "k") and hasattr(q, "a") else q.K


def check(a):
    dev = "cuda"
    data = data_stream(a.data)
    sim, cfg = build(REF[a.impl_method], a.preset, 0, dev)
    pk, _ = build(a.impl_method, a.preset, 0, dev)
    pk.ckpt = bool(a.ckpt)                                    # --ckpt: checkpointed packed model vs plain harness
    with torch.no_grad():
        for k in sim.P:
            assert torch.equal(sim.P[k], pk.P[k])
        for k in sim.Q:
            assert torch.equal(_ref_codes(sim.Q[k]), pk.M[k].codes()), k
    opts = [torch.optim.AdamW(list(m.P.values()), lr=cfg["fp_lr"], betas=(0.9, 0.95), weight_decay=0.0) for m in (sim, pk)]
    b = batches(data, a.batch or cfg["batch"], cfg["ctx"], 0, dev)
    out = []
    for step in range(a.steps):
        xb, yb = next(b)
        ls = train_step(sim, opts[0], xb, yb, a.lr, cfg["fp_lr"], False)
        lp = train_step(pk, opts[1], xb, yb, a.lr, cfg["fp_lr"], True)
        if (step + 1) % max(1, a.steps // 10) == 0 or step == 0:
            diff = sum(int((_ref_codes(sim.Q[k]) != pk.M[k].codes()).sum()) for k in sim.Q)
            tot = sum(q.K.numel() for q in sim.Q.values())
            r = dict(step=step + 1, loss_sim=ls, loss_packed=lp, code_mismatch_frac=diff / tot, method=a.impl_method,
                     ckpt=bool(a.ckpt))
            if isinstance(next(iter(pk.M.values())), PackedGPEFMat):    # codebooks too
                r["codebook_max_relerr"] = max(float(((sim.Q[k].a - pk.M[k].a).abs().max() + (sim.Q[k].b - pk.M[k].b).abs().max())
                                                     / sim.Q[k].span) for k in sim.Q)
            out.append(r)
            print(json.dumps(out[-1]), flush=True)
    return out


def _smi(args):
    import subprocess
    try:
        return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def gpu_snapshot():
    """Utilization, SM clock, memory used and number of compute processes on this job's GPU (CUDA_VISIBLE_DEVICES)."""
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    q = _smi(["-i", idx, "--query-gpu=utilization.gpu,clocks.sm,memory.used,pci.bus_id", "--format=csv,noheader,nounits"])
    try:
        util, clk, mem, bus = [x.strip() for x in q.split(",")]
    except ValueError:
        return None
    apps = _smi(["--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"])
    n = sum(1 for l in apps.splitlines() if l.split(",")[0].strip() == bus)
    return dict(util=int(util), sm_clock=int(clk), mem_used_MB=int(mem), n_procs=n)


def process_gpu_MB():
    for l in _smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        p = [x.strip() for x in l.split(",")]
        if len(p) == 2 and p[0] == str(os.getpid()):
            return float(p[1])
    return None


def paths_chosen():
    """Fused vs cuBLAS matmul choice per shape (pack_kernels._pick / pack_gpef_kernels._pick), for the record."""
    out = {}
    for mod in (PK, PGK):
        if mod is not None:
            out.update({"|".join(map(str, k)): v for k, v in mod._CHOICE.items()})
    return out


def measure(a, method, batch, steps, timing):
    dev = "cuda"
    import gc, srq_ext
    harness(); srq_ext._REG.clear(); gc.collect()             # free every earlier model before taking the baseline
    for dt in (torch.bfloat16, torch.float32):               # cuBLAS workspaces live in the caching allocator, one per
        z = torch.ones(1024, 1024, device=dev, dtype=dt, requires_grad=True)   # thread (autograd's backward thread
        (z @ z.T).sum().backward()                            # too): create them before the baseline
    del z
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    base_res = torch.cuda.memory_reserved()
    gpu0 = gpu_snapshot()
    model, cfg = build(method, a.preset, 0, dev)
    packed = method in PACKED
    if getattr(a, "ckpt", False):
        if not packed:
            raise SystemExit(f"--ckpt needs a packed/lean method (PackedGPT), not {method}")
        model.ckpt = True
    opt = torch.optim.AdamW(list(model.P.values()), lr=cfg["fp_lr"], betas=(0.9, 0.95), weight_decay=0.0)
    b = batches(data_stream(a.data), batch, cfg["ctx"], 0, dev)
    lr = {"packed_sr_tri": 0.01, "adam_qat_fast": 0.03, "adam8_qat_bnb": 0.03,
          "packed_rr": 0.01, "packed_rr_tri": 0.01, "srq_rot@b0": 0.01, "adam_qat_lean": 0.03, "adam8_qat_lean": 0.03, "adam8_qat": 0.03, "fp_muon": 0.0033, "muon_qat": 0.0033, "adam_qat": 0.03,
          "adamw_ste": 0.03, "fp_adam": 0.01}.get(method, 0.01)
    ts = []
    for s in range(steps):
        xb, yb = next(b)
        torch.cuda.synchronize(); t = time.perf_counter()
        train_step(model, opt, xb, yb, lr, cfg["fp_lr"], packed)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        if s == 1:                                            # steady state: optimizer states exist; drop the
            torch.cuda.empty_cache()                          # allocator cache left by warm-up (autotune, _pick timing)
            torch.cuda.reset_peak_memory_stats()              # so reserved memory reflects what a step needs
    persistent = torch.cuda.memory_allocated() - base
    peak = torch.cuda.max_memory_allocated() - base
    peak_res = torch.cuda.max_memory_reserved() - base_res
    proc_MB = process_gpu_MB()                                # whole process incl. CUDA context (end of timing)
    gpu1 = gpu_snapshot()
    nq = sum(pm.m * pm.n for pm in model.M.values()) if packed else sum(q.K.numel() for q in model.Q.values())
    nfp = sum(p.numel() for p in model.P.values())
    r = dict(method=method, preset=a.preset, batch=batch, ctx=cfg["ctx"], n_quant=nq, n_fp=nfp,
             persistent_MB=persistent / 2 ** 20, peak_MB=peak / 2 ** 20,
             persistent_bytes_per_quant_weight=(persistent - 12 * nfp) / nq,
             step_s=float(np.median(ts[3:])) if timing and len(ts) > 4 else None,
             step_p10_s=float(np.percentile(ts[3:], 10)) if timing and len(ts) > 4 else None,
             step_p90_s=float(np.percentile(ts[3:], 90)) if timing and len(ts) > 4 else None,
             peak_reserved_MB=peak_res / 2 ** 20, process_total_MB=proc_MB, ckpt=bool(getattr(a, "ckpt", False)),
             paths=paths_chosen() if PACKED.get(method, "").startswith(("triton", "gpef_triton")) else None, gpu_before=gpu0, gpu_after=gpu1, lr=lr,
             device=torch.cuda.get_device_name())
    del model, opt
    torch.cuda.empty_cache()
    return r


def train(a):
    """Full training of a packed method with the harness's protocol (qtrain.run: same init, batches from
    default_rng(seed), constant LR then linear decay over the last 30%, val on --eval_windows windows), for checking that
    the packed Triton kernels reach the simulated runs' val BPB, and for end-to-end wall-clock."""
    Q = harness()
    dev = "cuda"
    data, meta = Q.load_data(a.data)
    model, cfg = build(a.method, a.preset, a.seed, dev)
    model.ckpt = bool(a.ckpt)
    packed = a.method in PACKED
    opt = torch.optim.AdamW(list(model.P.values()), lr=cfg["fp_lr"], betas=(0.9, 0.95), weight_decay=0.0)
    rng = np.random.default_rng(a.seed)
    steps = a.train_steps or cfg["steps"]
    decay_start = int((1 - 0.3) * steps)
    torch.cuda.synchronize(); t0 = time.time()
    curve, losses = [], []
    for step in range(steps):
        xb, yb = Q.get_batch(data["train"], cfg["batch"], cfg["ctx"], rng, dev)
        mult = 1.0 if step < decay_start else (steps - step) / (steps - decay_start)
        losses.append(train_step(model, opt, xb, yb, a.lr * mult, cfg["fp_lr"] * mult, packed))
        if (step + 1) % 500 == 0:
            curve.append((step + 1, float(np.mean(losses[-500:]))))
            print(json.dumps(dict(step=step + 1, train=curve[-1][1], s_per_step=(time.time() - t0) / (step + 1))), flush=True)
    torch.cuda.synchronize(); secs = time.time() - t0
    val = Q.evaluate(model, data["val"], cfg["ctx"], dev, max_windows=a.eval_windows)
    chg = [pm.change_rate() for pm in model.M.values()] if packed else []
    return [dict(method=a.method, ref_method=REF.get(a.method), preset=a.preset, lr=a.lr, seed=a.seed, steps=steps,
                 batch=cfg["batch"], ctx=cfg["ctx"], val_nats=val, val_bpb=Q.to_bpb(val, meta["val"]),
                 val_windows=a.eval_windows, train_seconds=secs, ms_per_step=1000 * secs / steps, curve=curve,
                 changed_frac_mean=float(np.mean(chg)) if chg else None, peak_MB=torch.cuda.max_memory_allocated() / 2 ** 20,
                 ckpt=bool(a.ckpt), device=torch.cuda.get_device_name())]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "memory", "speed", "train"])
    ap.add_argument("--ckpt", action="store_true", help="per-block activation checkpointing (packed/lean methods)")
    ap.add_argument("--method", default="packed_rr_tri", help="train mode"); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train_steps", type=int, default=None); ap.add_argument("--eval_windows", type=int, default=2000)
    ap.add_argument("--preset", default="10M"); ap.add_argument("--data", default=None)
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--batch", type=int, default=None); ap.add_argument("--batches", default="1,4,16,64")
    ap.add_argument("--methods", default="packed_rr,srq_rot@b0,fp_muon,muon_qat,adam_qat,adamw_ste")
    ap.add_argument("--out", default=None)
    ap.add_argument("--time_steps", type=int, default=15, help="steps per (method, batch) in speed mode; median of steps 4+")
    ap.add_argument("--impl_method", default="packed_rr", choices=list(PACKED), help="packed variant for check")
    a = ap.parse_args()
    res = []
    if a.mode == "check":
        res = check(a)
    elif a.mode == "train":
        res = train(a)
        print(json.dumps(res[0]), flush=True)
    else:
        bs = [a.batch] if a.mode == "memory" and a.batch else [int(x) for x in a.batches.split(",")]
        for bsz in bs:
            for m in a.methods.split(","):
                try:
                    r = measure(a, m, bsz, 4 if a.mode == "memory" else a.time_steps, a.mode == "speed")
                except torch.OutOfMemoryError:
                    r = dict(method=m, preset=a.preset, batch=bsz, oom=True)
                    torch.cuda.empty_cache()
                print(json.dumps(r), flush=True)
                res.append(r)
    if a.out:
        with open(a.out, "a") as f:
            for r in res:
                f.write(json.dumps(dict(r, mode=a.mode)) + "\n")
