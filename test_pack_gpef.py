"""pack_gpef_kernels vs torch references: matmuls (bf16 tolerance) and the fused GPEF update vs PackedGPEFMat's torch
step (team_ext's own functions), three steps with the Triton state reset to the torch state before each step (so each
step is tested alone; carried-over differences grow chaotically, as for RR). Per-group float sums (rms, fits) are
ordered differently, so x differs by float rounding: a symbol or stored error may flip where x sits on a threshold or a
rounding tie, and that group's next fit moves. Require: symbol and error mismatches < 1e-4 of entries, codebooks equal
to 1e-5 (relative to span) in > 99.9% of groups, changed-symbol counts equal to 1e-4."""
import sys, os, types, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_gpef_kernels as PGK
from pack_rr import pack, unpack, PackedGPEFMat
torch.manual_seed(0)
dev = "cuda"
ok = True


def state(m, n, G, E, alpha):
    ng = m * n // G
    k = torch.randint(0, 4, (ng, G), device=dev, dtype=torch.uint8)
    span = 1.5 * alpha
    a = span * (0.6 + 0.8 * torch.rand(ng, device=dev))          # codebooks away from the initial values
    b = a * (0.1 + 0.6 * torch.rand(ng, device=dev))
    lv = (1 << (E - 1)) - 1 if E else 0
    err = torch.randint(-lv, lv + 1, (ng, G), device=dev, dtype=torch.int8)
    q = types.SimpleNamespace(m=m, n=n, k=k, a=a, b=b, err=err, span=span, E=E)
    return q


for (m, n, M) in [(864, 288, 512), (1152, 288, 37), (288, 1152, 4096), (2560, 640, 300)]:
    for E, G in [(0, 256), (0, 32), (4, 32), (8, 32)]:
        if (m * n) % G:
            continue
        q = state(m, n, G, E, 0.0371)
        ref = PackedGPEFMat(q, "gpef_torch")
        tri = PackedGPEFMat(q, "gpef_triton")
        W = ref.weight(torch.float32)
        x = torch.randn(M, n, device=dev).bfloat16(); dy = torch.randn(M, m, device=dev).bfloat16()
        y_ref = x.float() @ W.T; dx_ref = dy.float() @ W
        y = PGK.gmm_xwt(x, tri.p, tri.a, tri.b, G).float(); dx = PGK.gmm_xw(dy, tri.p, tri.a, tri.b, G).float()
        e1 = ((y - y_ref).norm() / y_ref.norm()).item(); e2 = ((dx - dx_ref).norm() / dx_ref.norm()).item()
        unp = torch.equal(PGK.gunpack_bf16(tri.p, tri.a, tri.b, G), ref.weight())
        worst, cb_bad, exact = 0.0, 0.0, True
        for step, lr in enumerate((0.3, 0.05, 0.3)):                # three steps, error feedback active from step 2
            tri.p, tri.a, tri.b = ref.p.clone(), ref.a.clone(), ref.b.clone()
            tri.err = ref.err.clone() if E else None
            gw = (torch.randn(m, n, device=dev) * torch.rand(m, 1, device=dev)).bfloat16()
            c0r, c0t = int(ref.cnt), int(tri.cnt)
            ref.lr = lr
            ref.update(gw.float())
            PGK.gpef_update(tri.p, tri.a, tri.b, tri.err, gw.contiguous(), tri.cnt, lr, tri.span, E, G)
            ms = (ref.symbols() != tri.symbols()).float().mean().item()
            me = (ref._dec() != tri._dec()).float().mean().item() if E else 0.0
            dev_g = torch.maximum((ref.a - tri.a).abs(), (ref.b - tri.b).abs()) / ref.span
            cb_bad = max(cb_bad, (dev_g > 1e-5).float().mean().item())
            exact &= ms == 0 and me == 0 and bool((dev_g == 0).all())
            worst = max(worst, ms, me)
            chg_ok = abs((int(ref.cnt) - c0r) - (int(tri.cnt) - c0t)) <= max(2, 1e-4 * m * n)
        good = e1 < 1e-2 and e2 < 1e-2 and unp and worst < 1e-4 and cb_bad < 1e-3 and chg_ok
        ok &= good
        print(f"m={m} n={n} M={M} E={E} G={G}: fwd {e1:.1e} bwd {e2:.1e} unpack_exact {unp} | per step: worst symbol/err "
              f"mismatch {worst:.1e}, groups with codebook diff > 1e-5 span {cb_bad:.1e}, bit-exact {exact} "
              f"{'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILURES")
