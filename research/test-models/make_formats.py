"""Write small model files in the formats ModelDive reads besides ONNX/PyTorch/safetensors/GGUF.

Run with the venv in native/.work/formats/venv (numpy<2, h5py, scipy, sklearn, xgboost,
lightgbm, onnx, skl2onnx, flatbuffers). Libraries that are not installed are skipped; for
TensorFlow Lite (TensorFlow is too heavy to install here) the FlatBuffer is written by hand from
the TFLite schema and the expected outputs come from a NumPy re-implementation of TF semantics.

Writes into ./formats/ : each model plus NAME.input.csv and NAME.expected.json
({"tensors": {name: [values...]}, "outputs": [[values...]], "library": "..."}).
Small files are also copied to native/crates/core/tests/fixtures/.
"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "formats")
FIX = os.path.join(HERE, "../../native/crates/core/tests/fixtures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIX, exist_ok=True)
rng = np.random.default_rng(7)


def save(name, expected, inp=None, fixture=True):
    if inp is not None:
        np.savetxt(os.path.join(OUT, name + ".input.csv"), np.asarray(inp, dtype=np.float64).reshape(1, -1), delimiter=",", fmt="%.9g")
    with open(os.path.join(OUT, name + ".expected.json"), "w") as f:
        json.dump(expected, f)
    if fixture:
        for fn in os.listdir(OUT):
            if fn == name or fn.startswith(name + "."):
                p = os.path.join(OUT, fn)
                if os.path.isfile(p) and os.path.getsize(p) < 200_000:
                    shutil.copy(p, FIX)


# ---------------------------------------------------------------- TensorFlow Lite (by hand)
def tflite_cnn():
    import make_tflite as mt
    x_shape = [1, 8, 8, 3]
    w1 = rng.normal(0, 0.5, (4, 3, 3, 3)).astype(np.float32)  # OHWI
    b1 = rng.normal(0, 0.1, (4,)).astype(np.float32)
    w2 = rng.normal(0, 0.5, (1, 3, 3, 4)).astype(np.float32)  # depthwise [1,H,W,C]
    b2 = rng.normal(0, 0.1, (4,)).astype(np.float32)
    w3 = rng.normal(0, 0.5, (5, 16)).astype(np.float32)
    b3 = rng.normal(0, 0.1, (5,)).astype(np.float32)
    T = mt.t
    tensors = [T("input", x_shape, mt.F32), T("conv/w", list(w1.shape), mt.F32, w1), T("conv/b", [4], mt.F32, b1),
               T("conv/out", [1, 8, 8, 4], mt.F32), T("dw/w", list(w2.shape), mt.F32, w2), T("dw/b", [4], mt.F32, b2),
               T("dw/out", [1, 4, 4, 4], mt.F32), T("pool/out", [1, 2, 2, 4], mt.F32), T("shape", [2], mt.I32, np.array([1, 16], np.int32)),
               T("flat", [1, 16], mt.F32), T("fc/w", [5, 16], mt.F32, w3), T("fc/b", [5], mt.F32, b3), T("logits", [1, 5], mt.F32), T("probs", [1, 5], mt.F32)]
    ops = [(3, [0, 1, 2], [3], "conv", [(0, "Uint8", 0), (1, "Int32", 1), (2, "Int32", 1), (3, "Uint8", 1), (4, "Int32", 1), (5, "Int32", 1)]),
           (4, [3, 4, 5], [6], "dw", [(0, "Uint8", 0), (1, "Int32", 2), (2, "Int32", 2), (3, "Int32", 1), (4, "Uint8", 3), (5, "Int32", 1), (6, "Int32", 1)]),
           (17, [6], [7], "pool", [(0, "Uint8", 1), (1, "Int32", 2), (2, "Int32", 2), (3, "Int32", 2), (4, "Int32", 2)]),
           (22, [7, 8], [9], "reshape", []), (9, [9, 10, 11], [12], "fc", []), (25, [12], [13], "softmax", [(0, "Float32", 1.0)])]
    with open(os.path.join(OUT, "tflite_cnn.tflite"), "wb") as f:
        f.write(mt.build(tensors, ops, [0], [13], "ModelDive hand-built TFLite CNN"))

    # NumPy reference with TF semantics.
    x = rng.normal(0, 1, x_shape).astype(np.float32)

    def conv(x, w, bias, stride, same, depthwise):
        n, h, wd, c = x.shape
        kh, kw = w.shape[1], w.shape[2]
        oh = -(-h // stride) if same else (h - kh) // stride + 1
        ow = -(-wd // stride) if same else (wd - kw) // stride + 1
        ph = max((oh - 1) * stride + kh - h, 0) if same else 0
        pw = max((ow - 1) * stride + kw - wd, 0) if same else 0
        xp = np.pad(x, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
        oc = w.shape[3] if depthwise else w.shape[0]
        y = np.zeros((n, oh, ow, oc), np.float64)
        for i in range(oh):
            for j in range(ow):
                patch = xp[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :]
                if depthwise:
                    y[:, i, j, :] = (patch * w[0]).sum(axis=(1, 2))
                else:
                    y[:, i, j, :] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
        return y + bias
    y = np.maximum(conv(x, w1, b1, 1, True, False), 0)
    y = np.clip(conv(y, w2, b2, 2, True, True), 0, 6)
    y = y.reshape(1, 2, 2, 2, 2, 4).max(axis=(2, 4))
    y = y.reshape(1, 16) @ w3.T + b3
    p = np.exp(y - y.max()); p /= p.sum()
    tensors = {"conv/w": w1.ravel().tolist(), "fc/w": w3.ravel().tolist(), "dw/b": b2.tolist()}
    save("tflite_cnn.tflite", {"library": "numpy %s (hand-built FlatBuffer, TFLite schema)" % np.__version__, "tensors": tensors, "outputs": [p.ravel().tolist()]}, x)


# ---------------------------------------------------------------- NumPy .npy
def npy():
    a = rng.normal(0, 1, (3, 4)).astype(np.float32)
    np.save(os.path.join(OUT, "weights_npy.npy"), a)
    save("weights_npy.npy", {"library": "numpy %s" % np.__version__, "tensors": {"weights_npy": a.ravel().tolist()}})



# ---------------------------------------------------------------- HDF5 / Keras (h5py)
def np_conv_same(x, w_hwio, bias, stride=1, same=True):
    n, h, wd, c = x.shape
    kh, kw = w_hwio.shape[0], w_hwio.shape[1]
    oh = -(-h // stride) if same else (h - kh) // stride + 1
    ow = -(-wd // stride) if same else (wd - kw) // stride + 1
    ph = max((oh - 1) * stride + kh - h, 0) if same else 0
    pw = max((ow - 1) * stride + kw - wd, 0) if same else 0
    xp = np.pad(x, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)))
    y = np.zeros((n, oh, ow, w_hwio.shape[3]))
    for i in range(oh):
        for j in range(ow):
            y[:, i, j] = np.tensordot(xp[:, i * stride:i * stride + kh, j * stride:j * stride + kw], w_hwio, axes=([1, 2, 3], [0, 1, 2]))
    return y + bias


def hdf5_generic():
    import h5py
    a = rng.normal(0, 1, (6, 7)).astype(np.float32)
    big = rng.normal(0, 1, (40, 33)).astype(np.float32)
    ints = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    dbl = rng.normal(0, 1, (5,))
    p = os.path.join(OUT, "weights_generic.h5")
    with h5py.File(p, "w") as f:
        f.create_dataset("plain", data=a)
        g = f.create_group("block/sub")
        g.create_dataset("chunked", data=big, chunks=(16, 8), compression="gzip", shuffle=True, fletcher32=True)
        f.create_dataset("ints", data=ints, chunks=(1, 3, 2))
        f.create_dataset("double", data=dbl)
        f.attrs["note"] = "ModelDive HDF5 test"
        f.attrs["scale"] = 0.5
    with h5py.File(p, "r") as f:
        tensors = {k: np.asarray(f[k]).ravel().astype(float).tolist() for k in ["plain", "block/sub/chunked", "ints", "double"]}
    save("weights_generic.h5", {"library": "h5py %s (HDF5 %s)" % (h5py.__version__, h5py.version.hdf5_version), "tensors": tensors})


def keras_layers():
    """A Sequential CNN and its weights, Keras-2 style (kernel HWIO / [in, out])."""
    w = {
        "conv2d": [rng.normal(0, 0.4, (3, 3, 2, 4)).astype(np.float32), rng.normal(0, 0.1, (4,)).astype(np.float32)],
        "batch_normalization": [rng.uniform(0.5, 1.5, 4).astype(np.float32), rng.normal(0, 0.1, 4).astype(np.float32), rng.normal(0, 0.1, 4).astype(np.float32), rng.uniform(0.5, 1.5, 4).astype(np.float32)],
        "dense": [rng.normal(0, 0.3, (16, 6)).astype(np.float32), rng.normal(0, 0.1, (6,)).astype(np.float32)],
        "dense_1": [rng.normal(0, 0.3, (6, 3)).astype(np.float32), rng.normal(0, 0.1, (3,)).astype(np.float32)],
    }
    layers = [
        {"class_name": "InputLayer", "config": {"batch_input_shape": [None, 6, 6, 2], "dtype": "float32", "name": "input_1"}},
        {"class_name": "Conv2D", "config": {"name": "conv2d", "filters": 4, "kernel_size": [3, 3], "strides": [1, 1], "padding": "same", "data_format": "channels_last", "dilation_rate": [1, 1], "activation": "relu", "use_bias": True}},
        {"class_name": "BatchNormalization", "config": {"name": "batch_normalization", "axis": [3], "epsilon": 0.001, "center": True, "scale": True}},
        {"class_name": "MaxPooling2D", "config": {"name": "max_pooling2d", "pool_size": [3, 3], "padding": "valid", "strides": [3, 3]}},
        {"class_name": "Flatten", "config": {"name": "flatten"}},
        {"class_name": "Dense", "config": {"name": "dense", "units": 6, "activation": "tanh", "use_bias": True}},
        {"class_name": "Dropout", "config": {"name": "dropout", "rate": 0.5}},
        {"class_name": "Dense", "config": {"name": "dense_1", "units": 3, "activation": "softmax", "use_bias": True}},
    ]
    x = rng.normal(0, 1, (1, 6, 6, 2)).astype(np.float32)
    k, b = w["conv2d"]
    y = np.maximum(np_conv_same(x, k, b), 0)
    g, be, m, v = w["batch_normalization"]
    y = (y - m) / np.sqrt(v + 1e-3) * g + be
    y = y.reshape(1, 2, 3, 2, 3, 4).max(axis=(2, 4)).reshape(1, 16)
    y = np.tanh(y @ w["dense"][0] + w["dense"][1])
    y = y @ w["dense_1"][0] + w["dense_1"][1]
    p = np.exp(y - y.max()); p /= p.sum()
    names = {"conv2d": ["kernel:0", "bias:0"], "batch_normalization": ["gamma:0", "beta:0", "moving_mean:0", "moving_variance:0"], "dense": ["kernel:0", "bias:0"], "dense_1": ["kernel:0", "bias:0"]}
    return w, names, layers, x, p


def keras_h5():
    import h5py
    w, names, layers, x, p = keras_layers()
    config = {"class_name": "Sequential", "config": {"name": "sequential", "layers": layers}}
    path = os.path.join(OUT, "keras_cnn.h5")
    with h5py.File(path, "w") as f:
        f.attrs["keras_version"] = "2.15.0"
        f.attrs["backend"] = "tensorflow"
        f.attrs["model_config"] = json.dumps(config)
        mw = f.create_group("model_weights")
        all_layers = [l["config"]["name"] for l in layers]
        mw.attrs["layer_names"] = np.array([n.encode() for n in all_layers])
        for ln in all_layers:
            g = mw.create_group(ln)
            wn = ["%s/%s" % (ln, n) for n in names.get(ln, [])]
            g.attrs["weight_names"] = np.array([n.encode() for n in wn]) if wn else np.array([], dtype="S1")
            for n, arr in zip(wn, w.get(ln, [])):
                g.create_dataset(n, data=arr)
    tensors = {"model_weights/conv2d/conv2d/kernel:0": w["conv2d"][0].ravel().tolist(), "model_weights/dense_1/dense_1/bias:0": w["dense_1"][1].tolist()}
    save("keras_cnn.h5", {"library": "h5py %s; outputs from NumPy (Keras not installed)" % h5py.__version__, "tensors": tensors, "outputs": [p.ravel().tolist()]}, x)


def keras_v3():
    """A Keras 3 .keras archive: functional model with a residual Add and Concatenate."""
    import h5py, zipfile, io
    d1 = [rng.normal(0, 0.4, (5, 5)).astype(np.float32), rng.normal(0, 0.1, (5,)).astype(np.float32)]
    d2 = [rng.normal(0, 0.4, (10, 2)).astype(np.float32), rng.normal(0, 0.1, (2,)).astype(np.float32)]
    hist = lambda n: {"class_name": "__keras_tensor__", "config": {"shape": [None, 5], "dtype": "float32", "keras_history": [n, 0, 0]}}
    layers = [
        {"module": "keras.layers", "class_name": "InputLayer", "name": "inp", "config": {"batch_shape": [None, 5], "dtype": "float32", "name": "inp"}, "inbound_nodes": []},
        {"module": "keras.layers", "class_name": "Dense", "name": "d1", "config": {"name": "d1", "units": 5, "activation": "relu", "use_bias": True}, "inbound_nodes": [{"args": [hist("inp")], "kwargs": {}}]},
        {"module": "keras.layers", "class_name": "Add", "name": "res", "config": {"name": "res"}, "inbound_nodes": [{"args": [[hist("d1"), hist("inp")]], "kwargs": {}}]},
        {"module": "keras.layers", "class_name": "Concatenate", "name": "cat", "config": {"name": "cat", "axis": -1}, "inbound_nodes": [{"args": [[hist("res"), hist("inp")]], "kwargs": {}}]},
        {"module": "keras.layers", "class_name": "Dense", "name": "d2", "config": {"name": "d2", "units": 2, "activation": {"module": "keras.activations", "class_name": "function", "config": "sigmoid"} , "use_bias": True}, "inbound_nodes": [{"args": [hist("cat")], "kwargs": {}}]},
    ]
    layers[4]["config"]["activation"] = "sigmoid"
    config = {"module": "keras", "class_name": "Functional", "config": {"name": "func", "layers": layers, "input_layers": [["inp", 0, 0]], "output_layers": [["d2", 0, 0]]}}
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        for ln, ws in [("d1", d1), ("d2", d2)]:
            g = f.create_group("layers/%s/vars" % ln)
            for i, a in enumerate(ws):
                g.create_dataset(str(i), data=a)
        f.create_group("layers/inp/vars")
    path = os.path.join(OUT, "keras_func.keras")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("metadata.json", json.dumps({"keras_version": "3.5.0", "date_saved": "2026-11-11"}))
        z.writestr("config.json", json.dumps(config))
        z.writestr("model.weights.h5", buf.getvalue())
    x = rng.normal(0, 1, (1, 5)).astype(np.float32)
    h = np.maximum(x @ d1[0] + d1[1], 0) + x
    c = np.concatenate([h, x], axis=-1)
    o = 1 / (1 + np.exp(-(c @ d2[0] + d2[1])))
    save("keras_func.keras", {"library": "h5py %s + zipfile; outputs from NumPy (Keras not installed)" % h5py.__version__, "tensors": {"layers/d1/vars/0": d1[0].ravel().tolist()}, "outputs": [o.ravel().tolist()]}, x)


# ---------------------------------------------------------------- classical ML
def tabular_data(kind):
    from sklearn.datasets import load_iris, load_breast_cancer, load_diabetes
    d = {"binary": load_breast_cancer, "multi": load_iris, "reg": load_diabetes}[kind]()
    X = d.data.astype(np.float32)
    return X, d.target


def save_rows(name, X, expected):
    np.savetxt(os.path.join(OUT, name + ".rows.csv"), X, delimiter=",", fmt="%.9g")
    expected["command"] = "predict"
    save(name, expected)


def xgboost_models():
    import xgboost as xgb
    lib = "xgboost %s" % xgb.__version__
    for kind, obj in [("binary", "binary:logistic"), ("multi", "multi:softprob"), ("reg", "reg:squarederror")]:
        X, y = tabular_data(kind)
        m = xgb.XGBClassifier(n_estimators=12, max_depth=3, objective=obj) if kind != "reg" else xgb.XGBRegressor(n_estimators=12, max_depth=3)
        m.fit(X, y)
        rows = X[::7][:20].copy()
        rows[0, 0] = np.nan
        for ext in ["json", "ubj"]:
            name = "xgb_%s.%s" % (kind, ext)
            m.get_booster().save_model(os.path.join(OUT, name))
            if kind == "reg":
                outs = [m.predict(rows).astype(float).tolist()]
            else:
                p = m.predict_proba(rows)
                outs = [m.predict(rows).astype(float).tolist(), p.ravel().astype(float).tolist()]
            save_rows(name, X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": [0] if kind != "reg" else []})


def lightgbm_models():
    import lightgbm as lgb
    lib = "lightgbm %s" % lgb.__version__
    for kind in ["binary", "multi", "reg"]:
        X, y = tabular_data(kind)
        m = (lgb.LGBMRegressor if kind == "reg" else lgb.LGBMClassifier)(n_estimators=10, num_leaves=7, verbose=-1)
        m.fit(X, y)
        rows = X[::7][:20].copy()
        rows[1, 2] = np.nan
        name = "lgb_%s.txt" % kind
        m.booster_.save_model(os.path.join(OUT, name))
        if kind == "reg":
            outs = [m.predict(rows).astype(float).tolist()]
        else:
            outs = [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()]
        save_rows(name, X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": [0] if kind != "reg" else []})
    # Categorical splits: a column of category codes (0..11) that matters, one with NaN.
    r = np.random.default_rng(3)
    n = 600
    cat = r.integers(0, 12, n).astype(np.float64)
    num = r.normal(0, 1, n)
    y = ((np.isin(cat, [1, 4, 5, 9]) * 1.5 + num) > 0.7).astype(int)
    X = np.stack([cat, num, r.normal(0, 1, n)], axis=1)
    m = lgb.LGBMClassifier(n_estimators=8, num_leaves=6, min_child_samples=5, cat_smooth=1, min_data_per_group=5, verbose=-1)
    m.fit(X, y, categorical_feature=[0])
    rows = X[:20].copy()
    rows[1, 0] = np.nan
    rows[2, 0] = 15  # a category never seen
    m.booster_.save_model(os.path.join(OUT, "lgb_cat.txt"))
    outs = [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()]
    save_rows("lgb_cat.txt", X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": [0]})


def onnx_ml_linear_svm():
    """scikit-learn linear models and SVMs (with a scaler pipeline) exported by skl2onnx.
    Reference: scikit-learn's own predict / predict_proba / decision_function."""
    import sklearn, skl2onnx
    from skl2onnx import to_onnx
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.svm import SVC, SVR, LinearSVC
    lib = "scikit-learn %s via skl2onnx %s" % (sklearn.__version__, skl2onnx.__version__)
    cases = [
        ("onnx_linreg", "reg", LinearRegression(), "predict"),
        ("onnx_logreg", "multi", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), "proba"),
        ("onnx_svc_rbf", "multi", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0)), "decision"),
        ("onnx_svc_poly", "binary", make_pipeline(StandardScaler(), SVC(kernel="poly", degree=2)), "decision"),
        ("onnx_svr", "reg", make_pipeline(StandardScaler(), SVR(kernel="rbf", C=50.0)), "predict"),
    ]
    for name, kind, m, how in cases:
        X, y = tabular_data(kind)
        m.fit(X, y)
        rows = X[::9][:16].copy()
        last = m.steps[-1][1] if hasattr(m, "steps") else m
        opts = {id(last): {"zipmap": False}} if isinstance(last, (LogisticRegression, SVC)) else None
        onx = to_onnx(m, X[:1], options=opts, target_opset={"": 17, "ai.onnx.ml": 3})
        path = os.path.join(OUT, name + ".onnx")
        with open(path, "wb") as f:
            f.write(onx.SerializeToString())
        if how == "predict":
            outs = [m.predict(rows).astype(float).ravel().tolist()]
            exact = []
        else:
            score = m.predict_proba(rows) if how == "proba" else m.decision_function(rows)
            if np.ndim(score) == 1:  # binary decision d: onnxruntime returns (d, -d) per row
                score = np.stack([score, -score], axis=1)
            outs = [m.predict(rows).astype(float).tolist(), np.asarray(score, float).ravel().tolist()]
            exact = [0]
        # Keep the ONNX runtime's view too: it is what the graph promises.
        import onnxruntime as ort
        got = ort.InferenceSession(path).run(None, {onx.graph.input[0].name: rows})
        ort_note = "onnxruntime %s max |d| vs scikit-learn %.2e" % (ort.__version__, float(np.abs(np.asarray(got[-1], float).ravel() - np.asarray(outs[-1])).max()))
        save_rows(name + ".onnx", X=rows, expected={"library": lib, "note": ort_note, "outputs": outs, "exact_outputs": exact})
        print(name, ort_note)


def sklearn_models():
    """scikit-learn estimators saved with pickle (protocol 4/5) and joblib. Reference: scikit-learn's
    own predict / predict_proba / decision_function / transform on the saved rows."""
    import pickle, joblib, sklearn
    from sklearn.pipeline import make_pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, Normalizer
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.svm import SVC, SVR, LinearSVC
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, GradientBoostingClassifier,
                                  GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    lib = "scikit-learn %s" % sklearn.__version__
    cases = [
        ("sk_linreg", "reg", LinearRegression(), "predict"),
        ("sk_ridge_minmax", "reg", make_pipeline(MinMaxScaler(), Ridge(alpha=0.5)), "predict"),
        ("sk_logreg_bin", "binary", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), "proba"),
        ("sk_logreg_multi", "multi", make_pipeline(RobustScaler(), LogisticRegression(max_iter=1000)), "proba"),
        ("sk_linsvc", "multi", make_pipeline(MaxAbsScaler(), LinearSVC(max_iter=5000)), "decision"),
        ("sk_linsvc_bin", "binary", make_pipeline(StandardScaler(), LinearSVC(max_iter=5000)), "decision"),
        ("sk_svc_rbf", "multi", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, decision_function_shape="ovo")), "decision"),
        ("sk_svc_bin", "binary", make_pipeline(StandardScaler(), SVC(kernel="poly", degree=2)), "decision"),
        ("sk_svr", "reg", make_pipeline(StandardScaler(), SVR(C=50.0)), "predict"),
        ("sk_tree_cls", "multi", DecisionTreeClassifier(max_depth=4, random_state=0), "proba"),
        ("sk_tree_reg", "reg", DecisionTreeRegressor(max_depth=5, random_state=0), "predict"),
        ("sk_forest_cls", "binary", RandomForestClassifier(n_estimators=8, max_depth=4, random_state=0), "proba"),
        ("sk_forest_reg", "reg", RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0), "predict"),
        ("sk_extra_cls", "multi", ExtraTreesClassifier(n_estimators=8, max_depth=4, random_state=0), "proba"),
        ("sk_gb_bin", "binary", GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=0), "proba"),
        ("sk_gb_multi", "multi", GradientBoostingClassifier(n_estimators=10, max_depth=2, random_state=0), "proba"),
        ("sk_gb_reg", "reg", GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=0), "predict"),
        ("sk_hgb_bin", "binary", HistGradientBoostingClassifier(max_iter=10, max_depth=3, random_state=0), "proba"),
        ("sk_hgb_multi", "multi", HistGradientBoostingClassifier(max_iter=8, max_depth=3, random_state=0), "proba"),
        ("sk_hgb_reg", "reg", HistGradientBoostingRegressor(max_iter=10, max_depth=3, random_state=0), "predict"),
        ("sk_kmeans", "multi", KMeans(n_clusters=3, n_init=3, random_state=0), "transform"),
        ("sk_pca", "binary", make_pipeline(StandardScaler(), PCA(n_components=4)), "transform"),
        ("sk_columns", "multi", make_pipeline(ColumnTransformer([("a", StandardScaler(), [0, 1]), ("b", MinMaxScaler(), [2, 3])]), LogisticRegression(max_iter=1000)), "proba"),
        ("sk_normalizer", "multi", make_pipeline(Normalizer(), LogisticRegression(max_iter=1000)), "proba"),
        ("sk_svc_proba", "multi", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, probability=True, random_state=0)), "proba"),
        ("sk_svc_proba_bin", "binary", make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=0)), "proba"),
    ]
    for i, (name, kind, m, how) in enumerate(cases):
        X, y = tabular_data(kind)
        X = X.astype(np.float64)
        m.fit(X, y) if how != "transform" or name != "sk_kmeans" else m.fit(X)
        rows = X[::11][:14].copy()
        if "hgb" in name or "tree" in name:
            rows[0, 0] = np.nan
        if how == "predict":
            outs = [np.asarray(m.predict(rows), float).ravel().tolist()]
            exact = []
        elif how == "transform":
            if name == "sk_kmeans":
                outs = [np.asarray(m.predict(rows), float).tolist(), np.asarray(m.transform(rows), float).ravel().tolist()]
                exact = [0]
            else:
                outs = [np.asarray(m.transform(rows), float).ravel().tolist()]
                exact = []
        else:
            score = m.predict_proba(rows) if how == "proba" else m.decision_function(rows)
            if np.ndim(score) == 1:
                score = np.stack([-score, score], axis=1)
            outs = [np.asarray(m.predict(rows), float).tolist(), np.asarray(score, float).ravel().tolist()]
            exact = [0]
        # Alternate the writers: joblib, pickle protocol 4, pickle protocol 5.
        ext = ["joblib", "pkl", "pkl"][i % 3]
        fn = name + "." + ext
        path = os.path.join(OUT, fn)
        if ext == "joblib":
            joblib.dump(m, path)
        else:
            with open(path, "wb") as f:
                pickle.dump(m, f, protocol=4 + (i % 3 == 2))
        save_rows(fn, X=rows, expected={"library": lib + (" (joblib %s)" % joblib.__version__ if ext == "joblib" else " (pickle)"), "outputs": outs, "exact_outputs": exact})
        print(fn, os.path.getsize(path))


def catboost_models():
    """CatBoost binary / multiclass / regression as .cbm and JSON. Run with an interpreter where
    catboost imports (native/.work/formats2/cbvenv: catboost needs pandas built for NumPy 2)."""
    import catboost
    lib = "catboost %s" % catboost.__version__
    for kind, loss in [("binary", "Logloss"), ("multi", "MultiClass"), ("reg", "RMSE")]:
        X, y = tabular_data(kind)
        cls = catboost.CatBoostRegressor if kind == "reg" else catboost.CatBoostClassifier
        m = cls(iterations=12, depth=3, loss_function=loss, verbose=0, random_seed=0)
        m.fit(X, y)
        rows = X[::7][:16].copy()
        if kind == "reg":
            outs = [m.predict(rows).astype(float).ravel().tolist()]
        else:
            p = m.predict_proba(rows)
            outs = [np.asarray(m.predict(rows), float).ravel().tolist(), p.ravel().astype(float).tolist()]
        for ext, fmt in [("cbm", "cbm"), ("json", "json")]:
            name = "cb_%s.%s" % (kind, ext)
            m.save_model(os.path.join(OUT, name), format=fmt)
            save_rows(name, X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": [0] if kind != "reg" else []})


def catboost_nonsym_models():
    """Round twelve: non-symmetric CatBoost trees (Depthwise and Lossguide growth), JSON export
    (the .cbm of these trees is not lowered yet). Run with native/.work/formats2/cbvenv."""
    import catboost
    lib = "catboost %s" % catboost.__version__
    for kind, policy, loss in [("reg", "Depthwise", "RMSE"), ("binary", "Lossguide", "Logloss"), ("multi", "Depthwise", "MultiClass")]:
        X, y = tabular_data(kind)
        cls = catboost.CatBoostRegressor if kind == "reg" else catboost.CatBoostClassifier
        extra = {"max_leaves": 9} if policy == "Lossguide" else {}
        m = cls(iterations=10, depth=4, grow_policy=policy, loss_function=loss, verbose=0, random_seed=0, **extra)
        m.fit(X, y)
        rows = X[::7][:16].copy()
        if kind == "reg":
            outs = [m.predict(rows).astype(float).ravel().tolist()]
        else:
            outs = [np.asarray(m.predict(rows), float).ravel().tolist(), m.predict_proba(rows).ravel().astype(float).tolist()]
        name = "cb_%s_%s.json" % (policy.lower(), kind)
        m.save_model(os.path.join(OUT, name), format="json")
        save_rows(name, X=rows, expected={"library": lib + " (grow_policy=%s)" % policy, "outputs": outs, "exact_outputs": [0] if kind != "reg" else []})


def xgboost_legacy():
    """The pre-1.0 binary layout, written by hand from a model's JSON (current XGBoost cannot
    write it any more): expected outputs are XGBoost's own predictions. Fixture only for the
    byte layout; the trees and predictions are real."""
    import struct, xgboost as xgb
    lib = "xgboost %s (legacy binary written by hand)" % xgb.__version__
    for kind, obj in [("binary", "binary:logistic"), ("multi", "multi:softprob"), ("reg", "reg:squarederror")]:
        X, y = tabular_data(kind)
        m = xgb.XGBClassifier(n_estimators=6, max_depth=3, objective=obj) if kind != "reg" else xgb.XGBRegressor(n_estimators=6, max_depth=3)
        m.fit(X, y)
        j = json.loads(m.get_booster().save_raw("json"))
        L = j["learner"]
        p = L["learner_model_param"]
        base = float(str(p["base_score"]).strip("[]").split(",")[0])
        trees = L["gradient_booster"]["model"]["trees"]
        info = L["gradient_booster"]["model"]["tree_info"]
        out = bytearray(b"binf")
        out += struct.pack("<fIiiiII", base, int(p["num_feature"]), int(p["num_class"]), 0, 0, 1, 0) + bytes(4 * 27)
        for sname in [L["objective"]["name"], "gbtree"]:
            out += struct.pack("<Q", len(sname)) + sname.encode()
        groups = max(1, int(p["num_class"]))
        out += struct.pack("<iiiiqii", len(trees), 1, int(p["num_feature"]), 0, 0, groups, 0) + bytes(4 * 32)
        for t in trees:
            n = len(t["left_children"])
            out += struct.pack("<iiiiii", 1, n, 0, 0, int(p["num_feature"]), 0) + bytes(4 * 31)
            parents = t.get("parents", [2147483647] * n)
            for i in range(n):
                sindex = int(t["split_indices"][i]) | (int(t["default_left"][i]) << 31)
                out += struct.pack("<iiiIf", int(parents[i]) if int(parents[i]) < 2**31 else -1, int(t["left_children"][i]), int(t["right_children"][i]), sindex, float(t["split_conditions"][i]))
            for i in range(n):
                out += struct.pack("<fffi", float(t["loss_changes"][i]), float(t["sum_hessian"][i]), float(t["base_weights"][i]), 0)
        out += struct.pack("<%di" % len(info), *[int(v) for v in info])
        name = "xgb_legacy_%s.model" % kind
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(bytes(out))
        rows = X[::7][:16].copy()
        rows[0, 1] = np.nan
        outs = [m.predict(rows).astype(float).ravel().tolist()] if kind == "reg" else [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()]
        save_rows(name, X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": [0] if kind != "reg" else []})


def pmml_models():
    """PMML 4.4 written by hand from fitted scikit-learn models (no PMML library here); expected
    outputs are scikit-learn's. Fixture only for the PMML writer side."""
    import sklearn
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    lib = "scikit-learn %s (PMML written by hand)" % sklearn.__version__

    def head(F, target, classes):
        dd = "".join('<DataField name="x%d" optype="continuous" dataType="double"/>' % i for i in range(F))
        if classes is None:
            dd += '<DataField name="%s" optype="continuous" dataType="double"/>' % target
        else:
            dd += '<DataField name="%s" optype="categorical" dataType="integer">%s</DataField>' % (target, "".join('<Value value="%d"/>' % c for c in classes))
        ms = "".join('<MiningField name="x%d"/>' % i for i in range(F)) + '<MiningField name="%s" usageType="target"/>' % target
        return ('<?xml version="1.0"?>\n<PMML xmlns="http://www.dmg.org/PMML-4_4" version="4.4"><Header><Application name="ModelDive fixture" version="1"/></Header>'
                '<DataDictionary numberOfFields="%d">%s</DataDictionary>' % (F + 1, dd)), "<MiningSchema>%s</MiningSchema>" % ms

    def tree_xml(t, classes, scale=1.0):
        tr = t.tree_
        def node(i, pred):
            if tr.children_left[i] < 0:
                v = tr.value[i][0]
                if classes is None:
                    return '<Node score="%r">%s</Node>' % (float(v[0]) * scale, pred)
                p = v / v.sum()
                dist = "".join('<ScoreDistribution value="%d" recordCount="%r"/>' % (c, float(p[k])) for k, c in enumerate(classes))
                return '<Node score="%d">%s%s</Node>' % (classes[int(np.argmax(p))], pred, dist)
            f, th = int(tr.feature[i]), float(tr.threshold[i])
            le = '<SimplePredicate field="x%d" operator="lessOrEqual" value="%r"/>' % (f, th)
            gt = '<SimplePredicate field="x%d" operator="greaterThan" value="%r"/>' % (f, th)
            return '<Node>%s%s%s</Node>' % (pred, node(tr.children_left[i], le), node(tr.children_right[i], gt))
        return node(0, "<True/>")

    cases = []
    X, y = tabular_data("multi"); X = X.astype(np.float64)
    m = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    h, ms = head(4, "y", [0, 1, 2])
    cases.append(("pmml_tree_cls", X, m, h + '<TreeModel functionName="classification">' + ms + tree_xml(m, [0, 1, 2]) + "</TreeModel></PMML>", "proba"))
    lr = LogisticRegression(max_iter=1000).fit(X, y)
    tables = "".join('<RegressionTable intercept="%r" targetCategory="%d">%s</RegressionTable>' % (float(lr.intercept_[k]), k, "".join('<NumericPredictor name="x%d" coefficient="%r"/>' % (j, float(lr.coef_[k, j])) for j in range(4))) for k in range(3))
    cases.append(("pmml_logreg", X, lr, h + '<RegressionModel functionName="classification" normalizationMethod="softmax">' + ms + tables + "</RegressionModel></PMML>", "proba"))
    X, y = tabular_data("reg"); X = X.astype(np.float64)
    h, ms = head(10, "y", None)
    m = DecisionTreeRegressor(max_depth=5, random_state=0).fit(X, y)
    cases.append(("pmml_tree_reg", X, m, h + '<TreeModel functionName="regression">' + ms + tree_xml(m, None) + "</TreeModel></PMML>", "predict"))
    rf = RandomForestRegressor(n_estimators=5, max_depth=4, random_state=0).fit(X, y)
    segs = "".join('<Segment id="%d"><True/><TreeModel functionName="regression">%s%s</TreeModel></Segment>' % (k, ms, tree_xml(t, None)) for k, t in enumerate(rf.estimators_))
    cases.append(("pmml_forest", X, rf, h + '<MiningModel functionName="regression">' + ms + '<Segmentation multipleModelMethod="average">' + segs + "</Segmentation></MiningModel></PMML>", "predict"))
    lin = LinearRegression().fit(X, y)
    table = '<RegressionTable intercept="%r">%s</RegressionTable>' % (float(lin.intercept_), "".join('<NumericPredictor name="x%d" coefficient="%r"/>' % (j, float(lin.coef_[j])) for j in range(10)))
    cases.append(("pmml_linreg", X, lin, h + '<RegressionModel functionName="regression">' + ms + table + "</RegressionModel></PMML>", "predict"))
    for name, X, m, text, how in cases:
        fn = name + ".pmml"
        with open(os.path.join(OUT, fn), "w") as f:
            f.write(text)
        rows = X[::9][:14].copy()
        if how == "predict":
            outs, exact = [m.predict(rows).astype(float).tolist()], []
        else:
            outs, exact = [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()], [0]
        save_rows(fn, X=rows, expected={"library": lib, "outputs": outs, "exact_outputs": exact})


def tflite_litert():
    """SPLIT/LOG_SOFTMAX, int8 and uint8 files, expected outputs from LiteRT's reference kernels."""
    import make_tflite as mt
    for name, fn, tol in [("tflite_split", mt.split_logsoftmax, None), ("tflite_int8", mt.int8_cnn, "lsb"), ("tflite_uint8", mt.uint8_fc, "lsb")]:
        data, x = fn(rng)
        path = os.path.join(OUT, name + ".tflite")
        with open(path, "wb") as f:
            f.write(data)
        outs, lib = mt.litert_run(path, x)
        exp = {"library": lib + " (hand-built FlatBuffer)", "outputs": outs}
        if tol:
            # Integer kernels requantise with a 31-bit fixed-point multiplier; a value within a hair
            # of a rounding tie can land one step away, so allow one quantisation step.
            exp["tolerance"] = {"tflite_int8": 0.1, "tflite_uint8": 1.0}[name]
        save(name + ".tflite", exp, x)
    # The older hand-built CNN, checked by the real interpreter as well.
    p = os.path.join(OUT, "tflite_cnn.tflite")
    x = np.loadtxt(os.path.join(OUT, "tflite_cnn.tflite.input.csv"), delimiter=",").astype(np.float32)
    outs, lib = mt.litert_run(p, x)
    exp = json.load(open(os.path.join(OUT, "tflite_cnn.tflite.expected.json")))
    if "litert" in exp["library"]:
        return
    worst = float(np.abs(np.array(outs[0]) - np.array(exp["outputs"][0])).max())
    print("tflite_cnn numpy reference vs %s: max |d| %.2e" % (lib, worst))
    exp["outputs"] = outs
    exp["library"] = lib + " (hand-built FlatBuffer)"
    save("tflite_cnn.tflite", exp)


def named_models():
    """Models fitted on named columns (and string classes): the readers must report the names."""
    import pandas as pd, joblib, sklearn, xgboost as xgb, lightgbm as lgb
    from sklearn.ensemble import GradientBoostingClassifier
    X, y = tabular_data("multi")
    cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.DataFrame(X, columns=cols)
    names = np.array(["setosa", "versicolor", "virginica"], dtype=object)[y]
    rows = X[::9][:12].copy()
    m = GradientBoostingClassifier(n_estimators=6, max_depth=2, random_state=0).fit(df, names)
    p = os.path.join(OUT, "sk_named.joblib")
    joblib.dump(m, p, compress=0)
    rdf = pd.DataFrame(rows, columns=cols)
    # The label output is strings (the class names); the probabilities carry the numbers.
    save_rows("sk_named.joblib", rows, {"library": "scikit-learn %s" % sklearn.__version__, "outputs": [None, m.predict_proba(rdf).ravel().astype(float).tolist()],
              "predicted": [str(c) for c in m.predict(rdf)], "feature_names": cols, "class_labels": [str(c) for c in m.classes_]})
    b = xgb.XGBClassifier(n_estimators=6, max_depth=2).fit(df, y)
    b.get_booster().save_model(os.path.join(OUT, "xgb_named.json"))
    save_rows("xgb_named.json", rows, {"library": "xgboost %s" % xgb.__version__, "outputs": [b.predict(rdf).astype(float).tolist(), b.predict_proba(rdf).ravel().astype(float).tolist()],
              "exact_outputs": [0], "feature_names": cols})
    l = lgb.LGBMRegressor(n_estimators=6, num_leaves=4, verbose=-1).fit(df, X[:, 0] * 2 + y)
    l.booster_.save_model(os.path.join(OUT, "lgb_named.txt"))
    save_rows("lgb_named.txt", rows, {"library": "lightgbm %s" % lgb.__version__, "outputs": [l.predict(rdf).astype(float).tolist()], "feature_names": cols})


def sklearn_compressed():
    """joblib's compressed files (zlib, gzip): the same pickle inside."""
    import joblib, sklearn
    from sklearn.ensemble import RandomForestClassifier
    X, y = tabular_data("multi")
    m = RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    rows = X[::11][:10].copy()
    kinds = [("zlib", ("zlib", 3)), ("gzip", ("gzip", 3)), ("xz", ("xz", 3)), ("lzma", ("lzma", 3)), ("bz2", ("bz2", 3))]
    try:
        import lz4  # noqa: F401
        kinds.append(("lz4", ("lz4", 3)))
    except ImportError:
        pass
    for tag, comp in kinds:
        name = "sk_%s.joblib" % tag
        joblib.dump(m, os.path.join(OUT, name), compress=comp)
        save_rows(name, rows, {"library": "scikit-learn %s, joblib %s (%s)" % (sklearn.__version__, joblib.__version__, tag), "outputs": [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()], "exact_outputs": [0]})


def sklearn_more():
    """Encoders in a ColumnTransformer selecting by name, one-vs-rest logistic regression,
    HistGradientBoosting with categorical splits, LightGBM categorical on fractional inputs."""
    import pandas as pd, joblib, sklearn, warnings
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    lib = "scikit-learn %s" % sklearn.__version__
    r = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame({"colour": r.integers(0, 4, n).astype(float), "size": r.integers(1, 4, n).astype(float), "w": r.normal(0, 1, n), "h": r.normal(0, 1, n)})
    y = ((df.colour == 2) * 1 + (df.w > 0.3) * 1 + (df["size"] == 3)).to_numpy()
    ct = ColumnTransformer([("hot", OneHotEncoder(drop="first", handle_unknown="ignore"), ["colour"]),
                            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["size"]),
                            ("num", StandardScaler(), ["w", "h"])])
    m = make_pipeline(ct, LogisticRegression(max_iter=500)).fit(df, y)
    rows = df.iloc[::9][:12].copy()
    rows.iloc[0, 1] = 7.0  # an unknown size
    rows.iloc[1, 0] = 9.0  # an unknown colour
    save_rows("sk_encoders.joblib", rows.to_numpy(), {"library": lib, "outputs": [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()], "exact_outputs": [0]})
    joblib.dump(m, os.path.join(OUT, "sk_encoders.joblib"), compress=0)
    save_rows("sk_encoders.joblib", rows.to_numpy(), {"library": lib, "outputs": [m.predict(rows).astype(float).tolist(), m.predict_proba(rows).ravel().astype(float).tolist()], "exact_outputs": [0]})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ovr = LogisticRegression(multi_class="ovr", max_iter=500).fit(df.to_numpy(), y)
        joblib.dump(ovr, os.path.join(OUT, "sk_ovr.joblib"), compress=0)
        rx = rows.to_numpy()
        save_rows("sk_ovr.joblib", rx, {"library": lib, "outputs": [ovr.predict(rx).astype(float).tolist(), ovr.predict_proba(rx).ravel().astype(float).tolist()], "exact_outputs": [0]})
    except TypeError as e:
        print("  multi_class='ovr' is gone in this scikit-learn:", e)
    X = df.to_numpy()
    hg = HistGradientBoostingClassifier(max_iter=6, max_depth=3, categorical_features=[0, 1], random_state=0).fit(X, y)
    joblib.dump(hg, os.path.join(OUT, "sk_hgb_cat.joblib"), compress=0)
    rx = X[::7][:14].copy()
    rx[0, 0] = np.nan
    save_rows("sk_hgb_cat.joblib", rx, {"library": lib, "outputs": [hg.predict(rx).astype(float).tolist(), hg.predict_proba(rx).ravel().astype(float).tolist()], "exact_outputs": [0]})
    import lightgbm as lgb
    l = lgb.LGBMRegressor(n_estimators=8, num_leaves=6, min_child_samples=3, verbose=-1).fit(df, y.astype(float), categorical_feature=["colour", "size"])
    l.booster_.save_model(os.path.join(OUT, "lgb_cat_frac.txt"))
    rx = X[::7][:14].copy()
    rx[:, 0] += np.linspace(-0.6, 0.9, len(rx))  # fractional and slightly negative categories
    rx[2, 0] = np.nan
    save_rows("lgb_cat_frac.txt", rx, {"library": "lightgbm %s" % lgb.__version__, "outputs": [l.booster_.predict(rx).astype(float).tolist()]})


GENERATORS = [sklearn_more, sklearn_compressed, named_models, pmml_models, xgboost_legacy, catboost_models, catboost_nonsym_models, sklearn_models, onnx_ml_linear_svm, xgboost_models, lightgbm_models, tflite_cnn, tflite_litert, npy, hdf5_generic, keras_h5, keras_v3]

if __name__ == "__main__":
    only = sys.argv[1:]
    for g in GENERATORS:
        if only and g.__name__ not in only:
            continue
        try:
            g()
            print("wrote", g.__name__)
        except ImportError as e:
            print("skipped", g.__name__, "-", e)
