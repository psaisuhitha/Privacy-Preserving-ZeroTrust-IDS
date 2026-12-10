r"""
verify_accounting.py  -  put in  src/   (READ-ONLY: changes no model, result or file)
 
Audits the privacy accounting of a finished DP run using its saved .json file.
  python src\verify_accounting.py                          (default: models\federated_lnn\fl_dp_noniid.json)
  python src\verify_accounting.py --json models\federated_lnn\centralized_dp_probe_nodrop.json
 
Checks: (1) bookkeeping: steps and sampling rate per client, (2) stored epsilon is reproduced by the
library, (3) an independent from-scratch RDP accountant agrees, (4) an independent from-scratch PLD
accountant agrees, (5) PLD <= RDP, (6) reported epsilon belongs to the worst client.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy import special, stats, optimize
from scipy.signal import fftconvolve
import federated_lnn as F
 
ROOT = Path(__file__).resolve().parent.parent
 
 
def rdp_own(q, s, a):                     # Mironov et al. 2019, integer order a, Poisson-subsampled Gaussian
    logs = [special.gammaln(a + 1) - special.gammaln(k + 1) - special.gammaln(a - k + 1)
            + (a - k) * math.log1p(-q) + (k * math.log(q) if k else 0.0) + (k * k - k) / (2 * s * s)
            for k in range(a + 1)]
    return special.logsumexp(logs) / (a - 1)
 
def eps_rdp_own(q, s, T, d):              # RDP -> (eps, delta) with the improved conversion (Balle et al. 2020)
    return min(T * rdp_own(q, s, a) + math.log1p(-1 / a) - (math.log(d) + math.log(a)) / (a - 1)
               for a in range(2, 257))
 
def eps_pld_own(q, sigma, T, delta, h=1e-4, lo=-10.0, hi=30.0):
    """From-scratch privacy-loss-distribution accountant (add/remove-one). Numerical, ~1% accurate."""
    x = np.arange(-12.0, 14.0, 1e-4) + 0.5e-4
    p0 = stats.norm.pdf(x, 0, sigma); p1 = (1 - q) * p0 + q * stats.norm.pdf(x, 1, sigma)
    ell = np.log(p1 / p0)
    mlo, mhi = int(round(lo / h)), int(round(hi / h)); n = mhi - mlo + 1
    def conv(a, ia, b, ib):
        c = np.clip(fftconvolve(a, b), 0, None); st = -mlo
        res = np.zeros(n); seg = c[st:st + n]; res[:len(seg)] = seg
        return res, ia + ib - ia * ib + c[st + n:].sum()
    worst = 0.0
    for dens, L in ((p1, ell), (p0, -ell)):
        m = np.rint(L / h).astype(np.int64); keep = (m >= mlo) & (m <= mhi)
        pmf = np.bincount(m[keep] - mlo, weights=(dens * 1e-4)[keep], minlength=n)
        base, binf, res, rinf, e = pmf, max(0.0, 1 - pmf.sum()), None, 0.0, T
        while e:
            if e & 1:
                res, rinf = (base.copy(), binf) if res is None else conv(res, rinf, base, binf)
            e >>= 1
            if e: base, binf = conv(base, binf, base, binf)
        ells = np.arange(mlo, mhi + 1) * h
        d = lambda eps: float((res[ells > eps] * (1 - np.exp(eps - ells[ells > eps]))).sum() + rinf)
        worst = max(worst, 0.0 if d(0.0) <= delta else optimize.brentq(lambda t: d(t) - delta, 0.0, hi - 1))
    return worst
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="models/federated_lnn/fl_dp_noniid.json")
    a = ap.parse_args()
    path = Path(a.json) if Path(a.json).is_absolute() else ROOT / a.json
    info = json.load(open(path))
    s, delta = info["sigma"], info["delta"]
    qs, steps = info["sampling_rate_per_client"], info["steps_per_client"]
    stored = info["epsilon_rdp_per_client"]; stored_pld = info.get("epsilon_pld_per_client")
    ok = []
    def check(name, good, detail=""):
        ok.append(good); print(("PASS " if good else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
 
    print(f"file: {path.name} | sigma={s} clip={info.get('clip')} delta={delta} | clients={len(qs)}\n")
    if "rounds" in info:
        exp = info["rounds"] * info["local_steps"]
        check("Step counter: every client applied exactly rounds x local_steps updates (no skipped/extra steps)",
              all(t == exp for t in steps), f"expected {exp}, got {sorted(set(steps))}")
        check("Sampling rate per client = batch / client size (Poisson sampling rate q)",
              all(abs(q - min(1.0, info["batch"] / n)) < 1e-9 for q, n in zip(qs, info["client_sizes"])))
    else:
        check("Step counter recorded", steps[0] > 0, str(steps))
    lib = [F.epsilon_rdp(q, s, t, delta) for q, t in zip(qs, steps)]
    check("Stored RDP epsilon is reproduced by the library for every client",
          all(abs(x - y) < 1e-6 for x, y in zip(lib, stored)), f"max {max(lib):.4f}")
    own = [eps_rdp_own(q, s, t, delta) for q, t in zip(qs, steps)]
    check("Independent from-scratch RDP accountant agrees (within 2%, never below library)",
          all(o >= l - 1e-6 and o <= l * 1.02 for o, l in zip(own, lib)), f"own max {max(own):.4f}")
    pld_own = [eps_pld_own(q, s, t, delta) for q, t in zip(qs, steps)]
    if stored_pld and all(v is not None for v in stored_pld):
        check("Independent from-scratch PLD accountant agrees with stored PLD epsilon (within 1%)",
              all(abs(o - l) <= 0.01 * l + 1e-4 for o, l in zip(pld_own, stored_pld)), f"own max {max(pld_own):.4f}")
        check("PLD <= RDP for every client (RDP is the conservative bound)",
              all(p <= r + 1e-6 for p, r in zip(stored_pld, stored)))
    sizes = info.get("client_sizes")
    if sizes:
        check("Reported epsilon is the worst client (smallest client, highest sampling rate)",
              int(np.argmax(stored)) == int(np.argmin(sizes)), f"client {int(np.argmax(stored)) + 1}")
    print(f"\n{sum(ok)}/{len(ok)} checks passed")
    print(f"REPORT: epsilon = {max(stored):.3f} (RDP, conservative) | tighter PLD bound = "
          f"{max(pld_own):.3f} | delta = {delta} | record-level DP per client, worst client")
 
 
if __name__ == "__main__":
    main()