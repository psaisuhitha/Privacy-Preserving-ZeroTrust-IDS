r"""
14_edge_cost.py  -  size, memory and latency of the four models (seed 1) for an edge controller.  READ-ONLY on every model/data file;
writes only revision\results\edge_cost.csv.

RUN IT ONLY WHEN NOTHING ELSE HEAVY IS RUNNING (otherwise the timings are wrong).

What is measured, per model A, B, C, D (revision\models\seed1):
  * parameters (total / trainable), size of the .keras file on disk, weight memory in float32 (= parameters x 4 bytes)
  * multiply-accumulates (MACs) per flow, computed exactly from the layer shapes (liquid layer: 3 steps x (W_in + W_rec))
  * activation memory per flow: sum of all layer output sizes x 4 bytes (upper bound, buffers are not reused)
  * latency for ONE flow (batch 1) and throughput (batch 1024) on ONE CPU thread, Keras and TensorFlow Lite (float32 and dynamic-range int8),
    median / 95th / 99th percentile over 1,000 single-flow calls after warm-up
  * for TensorFlow Lite: size of the .tflite file and agreement with the Keras decision at threshold 0.5 on 2,000 test flows
The numbers are for THIS computer (x86 laptop CPU, one thread), NOT for an industrial controller; they show the relative cost and that the
model is tiny, not the speed on a PLC or gateway.

Usage (from C:\CAPSTONE_PROJECT):   python revision\14_edge_cost.py
"""
import sys, time, tempfile, os
from pathlib import Path
import numpy as np, pandas as pd
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from lnn_model import SimpleLiquidLayer

SEED = 1
FILES = {"A": "A/lnn_final.keras", "B": "fl_noniid_B.keras", "C": "fl_noniid_C.keras", "D": "fl_dp_noniid_D.keras"}
N_CALLS, N_WARM, N_AGREE = 1000, 100, 20000


def macs(model):
    total = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.Dense):
            total += int(np.prod(l.kernel.shape))
        elif isinstance(l, SimpleLiquidLayer):
            total += l.steps * (int(np.prod(l.W_in.shape)) + int(np.prod(l.W_rec.shape)))
    return total


def activation_bytes(model):
    n = 0
    for l in model.layers:
        sh = l.output.shape if hasattr(l, "output") else None
        if sh is not None and len(sh) == 2:
            n += int(sh[1])
    return 4 * n


def pct(t):
    t = np.array(t) * 1e3
    return np.median(t), np.percentile(t, 95), np.percentile(t, 99)


def time_keras(model, X):
    f = tf.function(lambda x: model(x, training=False))
    x1 = tf.constant(X[:1])
    for _ in range(N_WARM): f(x1)
    ts = []
    for i in range(N_CALLS):
        x = tf.constant(X[i:i + 1]); t = time.perf_counter(); f(x).numpy(); ts.append(time.perf_counter() - t)
    xb = tf.constant(X[:1024]); f(xb)
    t = time.perf_counter()
    for _ in range(20): f(xb).numpy()
    return pct(ts), 20 * 1024 / (time.perf_counter() - t)


def tflite_bytes(model, quant):
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if quant: conv.optimizations = [tf.lite.Optimize.DEFAULT]
        return conv.convert()
    except Exception as e1:
        try:
            d = tempfile.mkdtemp(); model.export(d)
            conv = tf.lite.TFLiteConverter.from_saved_model(d)
            if quant: conv.optimizations = [tf.lite.Optimize.DEFAULT]
            return conv.convert()
        except Exception as e2:
            print("   TFLite conversion failed:", repr(e1)[:120], "|", repr(e2)[:120]); return None


def run_tflite(buf, X, p_keras):
    it = tf.lite.Interpreter(model_content=buf, num_threads=1); it.allocate_tensors()
    i_ = it.get_input_details()[0]["index"]; o_ = it.get_output_details()[0]["index"]
    def one(x):
        it.set_tensor(i_, x); it.invoke(); return it.get_tensor(o_)
    for k in range(N_WARM): one(X[k:k + 1])
    ts = []
    for k in range(N_CALLS):
        t = time.perf_counter(); one(X[k:k + 1]); ts.append(time.perf_counter() - t)
    pr = np.concatenate([one(X[k:k + 1])[:, 1] for k in range(len(p_keras))])
    return pct(ts), float(((pr >= .5) == (p_keras >= .5)).mean()), float(np.abs(pr - p_keras).max())


def main():
    syn = "--synthetic" in sys.argv
    if syn:
        rng = np.random.default_rng(0); X = rng.random((N_AGREE, 70)).astype(np.float32)
    else:
        X = pd.read_csv(ROOT / "revision" / "data" / "processed" / "test_scaled.csv", nrows=N_AGREE).drop(columns=["Label"]).to_numpy(np.float32)
    rows = []
    for tag, rel in FILES.items():
        f = ROOT / "revision" / "models" / f"seed{SEED}" / rel
        if not f.exists():
            print(f"{tag}: {f} missing, skipped"); continue
        print(f"\n=== model {tag} ===", flush=True)
        model = tf.keras.models.load_model(f, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        pk = model.predict(X, batch_size=4096, verbose=0)[:, 1]
        (m, p95, p99), thr = time_keras(model, X)
        r = {"model": tag, "params_total": int(model.count_params()),
             "params_trainable": int(sum(int(np.prod(v.shape)) for v in model.trainable_variables)),
             "keras_file_KB": round(os.path.getsize(f) / 1024, 1), "weights_float32_KB": round(model.count_params() * 4 / 1024, 1),
             "MACs_per_flow": macs(model), "activation_KB_per_flow": round(activation_bytes(model) / 1024, 2),
             "keras_1flow_median_ms": round(m, 3), "keras_1flow_p95_ms": round(p95, 3), "keras_1flow_p99_ms": round(p99, 3),
             "keras_throughput_flows_per_s_batch1024": round(thr)}
        for name, q in (("tflite_f32", False), ("tflite_int8dyn", True)):
            buf = tflite_bytes(model, q)
            if buf is None: continue
            (m2, p952, p992), agree, dmax = run_tflite(buf, X, pk[:2000])
            r.update({f"{name}_KB": round(len(buf) / 1024, 1), f"{name}_1flow_median_ms": round(m2, 3), f"{name}_1flow_p95_ms": round(p952, 3),
                      f"{name}_1flow_p99_ms": round(p992, 3), f"{name}_decision_agreement_2000": round(agree, 5), f"{name}_max_prob_diff": round(dmax, 5)})
        rows.append(r); print({k: v for k, v in r.items()}, flush=True)
    if not rows: raise SystemExit("no models found")
    d = pd.DataFrame(rows); out = ROOT / "revision" / "results" / ("edge_cost_synthetic.csv" if syn else "edge_cost.csv")
    d.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n", d.T.to_string(header=True)); print("\nsaved", out)


if __name__ == "__main__":
    main()