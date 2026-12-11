"""Kernel checks vs torch references: matmuls (bf16 tolerance) and the RR update (codes must match exactly)."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_kernels as PK
from pack_rr import pack, unpack
torch.manual_seed(0)
dev = "cuda"
PHI = PK.PHI
ok = True
for (m, n, M) in [(864, 288, 512), (1152, 288, 37), (288, 1152, 4096), (2560, 640, 300)]:
    c = torch.randint(0, 4, (m, n), device=dev, dtype=torch.uint8)
    p = pack(c).contiguous(); alpha = 0.0371
    W = ((c.float() - 1.5) * alpha)
    x = torch.randn(M, n, device=dev).bfloat16()
    dy = torch.randn(M, m, device=dev).bfloat16()
    y_ref = x.float() @ W.T; dx_ref = dy.float() @ W
    y = PK.mm_xwt(x, p, alpha).float(); dx = PK.mm_xw(dy, p, alpha).float()
    e1 = ((y - y_ref).norm() / y_ref.norm()).item(); e2 = ((dx - dx_ref).norm() / dx_ref.norm()).item()
    # RR update with identical gw and the Triton u0
    gw = torch.randn(m, n, device=dev).bfloat16()
    useed, t, lr = 987654321, 7, 0.3
    K = c.float() - 1.5
    g = gw.float()
    xn = (K - lr * g / g.square().mean().sqrt()).clamp(-1.5, 1.5)
    yv = xn - 0.5; lo = torch.floor(yv)
    thr = torch.frac(PK.rand_u0((m, n), useed, dev) + (t * PHI) % 1.0)
    xq = (lo + (thr < (yv - lo)).float() + 0.5).clamp(-1.5, 1.5)
    c_ref = (xq + 1.5).round().to(torch.uint8)
    cnt = torch.zeros((), dtype=torch.int32, device=dev)
    p2 = p.clone(); PK.rr_update(p2, gw.contiguous(), lr, useed, t, cnt)
    c_new = unpack(p2)
    mism = (c_new != c_ref).sum().item(); chg = (c_ref != c).sum().item()
    good = e1 < 1e-2 and e2 < 1e-2 and mism == 0 and cnt.item() == chg
    ok &= good
    print(f"m={m} n={n} M={M}: fwd relerr {e1:.1e} bwd relerr {e2:.1e} | update mismatches {mism}/{m*n}, changed {chg} (kernel count {cnt.item()}) {'OK' if good else 'FAIL'}")
# packed SR: same update with a fresh uniform per step (seed PK.sr_seed); check vs torch on the same uniforms, and that
# two steps use different uniforms
for (m, n) in [(864, 288), (2560, 640)]:
    c = torch.randint(0, 4, (m, n), device=dev, dtype=torch.uint8)
    gw = torch.randn(m, n, device=dev).bfloat16()
    useed, lr = 1000013, 0.3
    K = c.float() - 1.5; g = gw.float()
    xn = (K - lr * g / g.square().mean().sqrt()).clamp(-1.5, 1.5)
    yv = xn - 0.5; lo = torch.floor(yv)
    res = []
    for t in (3, 4):
        u = PK.rand_u0((m, n), PK.sr_seed(useed, t), dev)
        c_ref = ((lo + (u < (yv - lo)).float() + 0.5).clamp(-1.5, 1.5) + 1.5).round().to(torch.uint8)
        cnt = torch.zeros((), dtype=torch.int32, device=dev)
        p2 = pack(c).contiguous(); PK.rr_update(p2, gw.contiguous(), lr, useed, t, cnt, sr=True)
        mism = (unpack(p2) != c_ref).sum().item()
        res.append((mism, u))
    fresh = not torch.equal(res[0][1], res[1][1])
    good = res[0][0] == 0 and res[1][0] == 0 and fresh
    ok &= good
    print(f"SR m={m} n={n}: update mismatches {res[0][0]}, {res[1][0]}; uniforms differ across steps {fresh} {'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILURES")
c = torch.randint(0, 4, (640, 2560), device=dev, dtype=torch.uint8)
w = PK.unpack_bf16(pack(c).contiguous(), 0.0371)
print("unpack_bf16 exact:", torch.equal(w, ((c.float() - 1.5) * 0.0371).bfloat16()))
X = (torch.randn(640, 2560, device=dev) * 1.2)
X[0, :8] = torch.tensor([-2., -1., 0., 1., 2., 0.5, -0.5, 1.5], device=dev)   # ties of round(X - .5)
wl = PK.lean_weight(X, 0.0371)
print("lean_weight exact:", torch.equal(wl, ((torch.round(X - 0.5) + 0.5).clamp(-1.5, 1.5) * 0.0371).bfloat16()))
