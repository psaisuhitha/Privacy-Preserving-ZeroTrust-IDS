"""
verify_dp.py  -  put in  src/    Run:  python src\\verify_dp.py
Checks (on synthetic data, ~1-2 minutes) that the model, DP-SGD step and privacy accounting
are implemented correctly. Prints PASS/FAIL for each check.
"""
import numpy as np, tensorflow as tf
from scipy.optimize import brentq
from scipy.stats import norm as gauss
from lnn_model import build_lnn_model
import federated_lnn as F
 
results = []
def check(name, ok, detail=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
 
tf.keras.utils.set_random_seed(0)
 
# 1. original model unchanged (paper Table 1)
m = build_lnn_model(70)
trainable = int(sum(np.prod(v.shape) for v in m.trainable_variables))
check("Original LNN (BatchNorm+dropout+L2): 89,474 params, 88,450 trainable (paper Table 1)",
      m.count_params() == 89474 and trainable == 88450, f"{m.count_params():,} / {trainable:,}")
rates = [l.rate for l in m.layers if l.__class__.__name__ == "Dropout"]
check("Original dropout rates 0.4,0.4,0.5,0.5,0.6,0.5", rates == [0.4, 0.4, 0.5, 0.5, 0.6, 0.5], str(rates))
 
# 2. DP variant differs only in normalisation
d = build_lnn_model(70, norm="layer")
diff = [(a.name, b.name) for a, b in zip(m.layers, d.layers) if a.name != b.name]
check("DP model = same LNN with only the 3 BatchNorm layers -> LayerNorm",
      len(diff) == 3 and int(sum(np.prod(v.shape) for v in d.trainable_variables)) == 88450, str(diff))
 
# 3. per-record clipped gradients == independent loop reference
def reference(model, X, y, clip, cw):
    tv = model.trainable_variables; tot = [np.zeros(v.shape, np.float32) for v in tv]
    for i in range(len(X)):
        with tf.GradientTape() as t:
            p = model(X[i:i + 1], training=False)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y[i:i + 1], p)) * cw[int(y[i])]
            if model.losses: loss += tf.add_n(model.losses)
        g = t.gradient(loss, tv); g = [tf.zeros_like(v) if gi is None else gi for gi, v in zip(g, tv)]
        n = float(tf.sqrt(sum(tf.reduce_sum(gi ** 2) for gi in g))); f = min(1.0, clip / (n + 1e-12))
        tot = [a + f * gi.numpy() for a, gi in zip(tot, g)]
    return tot
X, y = F.synthetic(24, 5)
dm = build_lnn_model(70, norm="layer")
for clip in (0.05, 5.0):
    got = F.make_clipped_grad_fn(dm, [1.0, 2.0], clip, training=False)(tf.constant(X), tf.constant(y))
    ref = reference(dm, X, y, clip, [1.0, 2.0])
    err = max(float(np.abs(g.numpy() - r).max()) for g, r in zip(got, ref))
    check(f"Per-record clipping matches reference loop (clip={clip}, incl. L2 and class weights)", err < 1e-5, f"max diff {err:.1e}")
tot = np.sqrt(sum(float((g ** 2).numpy().sum()) for g in F.make_clipped_grad_fn(dm, [1.0, 1.0], 0.05, False)(tf.constant(X), tf.constant(y))))
check("Sensitivity bound: ||sum of 24 clipped grads|| <= 24 x clip", tot <= 24 * 0.05 + 1e-6, f"{tot:.4f} <= {24 * 0.05:.4f}")
 
# 4. noise scale
z = tf.zeros(400000); s = 1.3; c = 0.7
noisy = F.noisy_mean_gradient([z], s, c, 1.0)[0].numpy()
check("Gaussian noise std = sigma x clip", abs(noisy.std() - s * c) / (s * c) < 0.01, f"{noisy.std():.4f} vs {s * c:.4f}")
 
# 5. privacy accounting
def analytic_eps(sigma, delta):      # exact Gaussian mechanism (Balle & Wang 2018), q=1, 1 step
    f = lambda e: gauss.cdf(1 / (2 * sigma) - e * sigma) - np.exp(e) * gauss.cdf(-1 / (2 * sigma) - e * sigma) - delta
    return brentq(f, 1e-9, 60)
ex = analytic_eps(1.0, 1e-6); pl = F.epsilon_pld(1.0, 1.0, 1); rd = F.epsilon_rdp(1.0, 1.0, 1)
check("PLD accountant matches exact analytic Gaussian epsilon (q=1, sigma=1, delta=1e-6)",
      pl is not None and abs(pl - ex) / ex < 0.02, f"PLD {pl:.3f} vs exact {ex:.3f}")
check("RDP epsilon is a valid (>= exact) upper bound", rd >= ex - 1e-6, f"RDP {rd:.3f} >= exact {ex:.3f}")
q = 2048 / 353131
e1, e2 = F.epsilon_rdp(q, 1.0, 1500), F.epsilon_pld(q, 1.0, 1500)
check("Subsampled accounting: PLD <= RDP (RDP is the conservative reported value)", e2 is not None and e2 <= e1 + 1e-6, f"RDP {e1:.3f}, PLD {e2:.3f}")
check("Epsilon grows with steps and shrinks with sigma",
      F.epsilon_rdp(q, 1.0, 3000) > e1 > F.epsilon_rdp(q, 1.0, 100) and F.epsilon_rdp(q, 1.5, 1500) < e1)
 
# 6. dropout inside the per-record (vectorised) gradient pass
dm2 = build_lnn_model(70, norm="layer")
xs = tf.constant(np.tile(X[:1], (16, 1)))
f_tr = lambda x: dm2(x[None, :], training=True)[0]
f_in = lambda x: dm2(x[None, :], training=False)[0]
a1 = tf.vectorized_map(f_tr, xs).numpy(); a2 = tf.vectorized_map(f_tr, xs).numpy(); inf = tf.vectorized_map(f_in, xs).numpy()
check("Dropout is ACTIVE in the DP gradient pass (differs from inference)", float(np.abs(a1 - inf).max()) > 1e-4)
check("Dropout masks are re-drawn on every call", float(np.abs(a1 - a2).max()) > 1e-4)
shared = float(a1.std(axis=0).max()) < 1e-6
print("INFO  dropout mask is " + ("SHARED by all records inside one micro-batch (TensorFlow vectorised_map behaviour). "
      "This does not affect the privacy guarantee (mask is data-independent, clipping still bounds each record), "
      "but it is not identical to standard per-record dropout; mention it in the report." if shared
      else "independent per record."))
 
print(f"\n{sum(results)}/{len(results)} checks passed")