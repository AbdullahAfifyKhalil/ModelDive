"""Write small Caffe, Darknet, NCNN, MNN, MXNet and PaddlePaddle models with reference outputs.

Run with native/.work/formats5/venv (system site packages of the repo .venv: numpy, torch, cv2;
plus ncnn, MNN); `paddle` with native/.work/formats5/pd26 (paddlepaddle 2.6.2), `paddle_pir` (Paddle 3.x PIR JSON) with
native/.work/formats5/venv (paddlepaddle 3.3):
    venv/bin/python make_formats5.py [caffe] [darknet] [ncnn] [mnn] [mxnet] [paddle]

Caffe and Darknet files are written by hand from the format specs (caffe.proto, darknet's
parser.c); their outputs are checked twice: an independent NumPy implementation and OpenCV's
cv2.dnn importer (readNetFromCaffe / readNetFromDarknet), which must agree before anything is saved.
NCNN files are written by hand too and run in the ncnn Python bindings; MNN models are converted
from ONNX (written by torch) with MNNConvert and run in MNN; Paddle models are saved by
paddle.jit.save / paddle.static and run by paddle.inference. MXNet has no working package on this
machine (arm64): its files are written from the format (symbol JSON + NDArray list) and checked
against NumPy only ("fixture only").

Writes into ./formats/ like make_formats3.py; models under 200 KB are copied to the fixtures.
"""
import json, os, shutil, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "formats")
FIX = os.path.join(HERE, "../../native/crates/core/tests/fixtures")
WORK = os.path.join(HERE, "../../native/.work/formats5")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(5)


def save(name, expected, inp=None, extra=(), fixture=True):
    if inp is not None:
        np.savetxt(os.path.join(OUT, name + ".input.csv"), np.asarray(inp, dtype=np.float64).reshape(1, -1), delimiter=",", fmt="%.9g")
    expected.setdefault("model", name)
    with open(os.path.join(OUT, name + ".expected.json"), "w") as f:
        json.dump(expected, f)
    parts = [name, *extra]
    size = sum(os.path.getsize(os.path.join(OUT, p)) for p in parts)
    if not fixture or size >= 200_000:
        print("  (not a fixture)", name, size)
        return
    for p in parts + [name + ".input.csv", name + ".expected.json"]:
        if os.path.exists(os.path.join(OUT, p)):
            shutil.copy(os.path.join(OUT, p), FIX)


def flat(a):
    return [float(v) for v in np.asarray(a, dtype=np.float64).reshape(-1)]


def agree(a, b, what, tol=1e-4):
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))
    assert err <= tol, (what, err)
    print("  %s: numpy and reference agree (max rel %.2g)" % (what, err))


# ------------------------------------------------------------ NumPy reference ops (NCHW)
def conv(x, w, b=None, stride=(1, 1), pad=(0, 0, 0, 0), dil=(1, 1), group=1):
    n, c, h, wd = x.shape
    o, cg, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[2]), (pad[1], pad[3])))
    oh = (xp.shape[2] - dil[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (xp.shape[3] - dil[1] * (kw - 1) - 1) // stride[1] + 1
    out = np.zeros((n, o, oh, ow), np.float64)
    og = o // group
    for g in range(group):
        xs = xp[:, g * cg:(g + 1) * cg]
        for i in range(kh):
            for j in range(kw):
                patch = xs[:, :, i * dil[0]: i * dil[0] + stride[0] * (oh - 1) + 1: stride[0], j * dil[1]: j * dil[1] + stride[1] * (ow - 1) + 1: stride[1]]
                out[:, g * og:(g + 1) * og] += np.einsum("nchw,oc->nohw", patch, w[g * og:(g + 1) * og, :, i, j])
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out


def deconv(x, w, b=None, stride=(1, 1), pad=(0, 0)):
    # w: [C_in, C_out, kh, kw], group 1
    n, c, h, wd = x.shape
    _, o, kh, kw = w.shape
    full = np.zeros((n, o, (h - 1) * stride[0] + kh, (wd - 1) * stride[1] + kw))
    for i in range(h):
        for j in range(wd):
            full[:, :, i * stride[0]: i * stride[0] + kh, j * stride[1]: j * stride[1] + kw] += np.einsum("nc,cokl->nokl", x[:, :, i, j], w)
    out = full[:, :, pad[0]: full.shape[2] - pad[0], pad[1]: full.shape[3] - pad[1]]
    if b is not None:
        out = out + b.reshape(1, -1, 1, 1)
    return out


def pool(x, k, s, pad=(0, 0, 0, 0), mode="max", ceil=False, include_pad=True, out_hw=None):
    n, c, h, w = x.shape
    def size(i, kk, ss, p0, p1):
        room = i + p0 + p1 - kk
        o = (-(-room // ss) if ceil else room // ss) + 1
        if ceil and (o - 1) * ss >= i + p0:
            o -= 1
        return o
    oh, ow = out_hw or (size(h, k[0], s[0], pad[0], pad[2]), size(w, k[1], s[1], pad[1], pad[3]))
    out = np.zeros((n, c, oh, ow))
    for i in range(oh):
        for j in range(ow):
            y0, x0 = i * s[0] - pad[0], j * s[1] - pad[1]
            y1, x1 = y0 + k[0], x0 + k[1]
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y1, h), min(x1, w)
            win = x[:, :, ys:ye, xs:xe]
            if mode == "max":
                out[:, :, i, j] = win.max(axis=(2, 3)) if win.size else -np.inf
            else:
                if include_pad:
                    cnt = (min(y1, h + pad[2]) - y0) * (min(x1, w + pad[3]) - x0)
                else:
                    cnt = (ye - ys) * (xe - xs)
                out[:, :, i, j] = win.sum(axis=(2, 3)) / max(cnt, 1)
    return out


def lrn(x, size, alpha, beta, k):
    sq = x ** 2
    c = x.shape[1]
    out = np.empty_like(x)
    for i in range(c):
        lo, hi = max(0, i - (size - 1) // 2), min(c, i + size // 2 + 1)
        out[:, i] = x[:, i] / (k + alpha / size * sq[:, lo:hi].sum(axis=1)) ** beta
    return out


def softmax(x, axis=1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


sigmoid = lambda x: 1 / (1 + np.exp(-x))


# ------------------------------------------------------------ protobuf writer
def varint(v):
    v &= (1 << 64) - 1
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def fld(num, wire, payload):
    return varint((num << 3) | wire) + payload


def pstr(num, s):
    b = s.encode() if isinstance(s, str) else s
    return fld(num, 2, varint(len(b)) + b)


def pint(num, v):
    return fld(num, 0, varint(int(v)))


def pfloat(num, v):
    return fld(num, 5, struct.pack("<f", v))


def pmsg(num, body):
    return fld(num, 2, varint(len(body)) + body)


def packed_f32(num, arr):
    return pstr(num, np.asarray(arr, "<f4").tobytes())


def packed_int(num, arr):
    return pstr(num, b"".join(varint(int(v)) for v in arr))


# ------------------------------------------------------------ Caffe
def caffe_models():
    import cv2
    lib = "opencv %s (cv2.dnn readNetFromCaffe)" % cv2.__version__
    r = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.5

    def blob(a, legacy=False):
        a = np.asarray(a, np.float32)
        if legacy:  # num/channels/height/width
            d = list(a.shape)
            d = [1] * (4 - len(d)) + d
            head = b"".join(pint(i + 1, v) for i, v in enumerate(d))
        else:
            head = pmsg(7, packed_int(1, a.shape))
        return head + packed_f32(5, a.reshape(-1))

    # --- V2 network: prototxt (structure) + caffemodel (weights)
    W = {
        "conv1": [r(6, 3, 3, 3), r(6)],
        "bn1": [r(6) * 0.2, np.abs(r(6)) + 0.5, np.array([2.0], np.float32)],
        "scale1": [r(6) + 1.0, r(6)],
        "conv2": [r(6, 3, 3, 3), r(6)],
        "prelu2": [np.abs(r(6)) * 0.3],
        "deconv": [r(3, 3, 2, 2), r(3)],
        "fc": [r(5, 3 * 6 * 6 + 3 * 6 * 6), r(5)],
    }
    proto = """name: "md_caffe_cnn"
layer { name: "data" type: "Input" top: "data" input_param { shape { dim: 1 dim: 3 dim: 12 dim: 12 } } }
layer { name: "conv1" type: "Convolution" bottom: "data" top: "conv1" convolution_param { num_output: 6 kernel_size: 3 pad: 1 } }
layer { name: "bn1" type: "BatchNorm" bottom: "conv1" top: "conv1" batch_norm_param { use_global_stats: true eps: 0.001 } }
layer { name: "scale1" type: "Scale" bottom: "conv1" top: "conv1" scale_param { bias_term: true } }
layer { name: "relu1" type: "ReLU" bottom: "conv1" top: "conv1" }
layer { name: "pool1" type: "Pooling" bottom: "conv1" top: "pool1" pooling_param { pool: MAX kernel_size: 3 stride: 2 } }
layer { name: "norm1" type: "LRN" bottom: "pool1" top: "norm1" lrn_param { local_size: 3 alpha: 0.5 beta: 0.75 } }
layer { name: "conv2" type: "Convolution" bottom: "norm1" top: "conv2" convolution_param { num_output: 6 kernel_size: 3 pad: 1 group: 2 } }
layer { name: "prelu2" type: "PReLU" bottom: "conv2" top: "conv2" }
layer { name: "slice" type: "Slice" bottom: "conv2" top: "a" top: "b" slice_param { axis: 1 slice_point: 3 } }
layer { name: "sig" type: "Sigmoid" bottom: "a" top: "sa" }
layer { name: "tanh" type: "TanH" bottom: "b" top: "tb" }
layer { name: "sum" type: "Eltwise" bottom: "sa" bottom: "tb" top: "s" eltwise_param { operation: SUM coeff: 0.5 coeff: -2 } }
layer { name: "prod" type: "Eltwise" bottom: "sa" bottom: "tb" top: "p" eltwise_param { operation: PROD } }
layer { name: "elu" type: "ELU" bottom: "p" top: "p" elu_param { alpha: 0.7 } }
layer { name: "deconv" type: "Deconvolution" bottom: "s" top: "d" convolution_param { num_output: 3 kernel_size: 2 stride: 2 } }
layer { name: "pool2" type: "Pooling" bottom: "d" top: "d2" pooling_param { pool: AVE kernel_size: 3 stride: 2 } }
layer { name: "cat" type: "Concat" bottom: "d2" bottom: "p" top: "cat" concat_param { axis: 1 } }
layer { name: "drop" type: "Dropout" bottom: "cat" top: "cat" dropout_param { dropout_ratio: 0.5 } }
layer { name: "flat" type: "Flatten" bottom: "cat" top: "flat" }
layer { name: "fc" type: "InnerProduct" bottom: "flat" top: "fc" inner_product_param { num_output: 5 } }
layer { name: "prob" type: "Softmax" bottom: "fc" top: "prob" }
"""
    x = rng.standard_normal((1, 3, 12, 12)).astype(np.float32)
    # NumPy reference.
    h = conv(x, W["conv1"][0], W["conv1"][1], pad=(1, 1, 1, 1))
    mean, var, sf = W["bn1"]
    h = (h - (mean / sf[0]).reshape(1, -1, 1, 1)) / np.sqrt((var / sf[0]).reshape(1, -1, 1, 1) + 0.001)
    h = h * W["scale1"][0].reshape(1, -1, 1, 1) + W["scale1"][1].reshape(1, -1, 1, 1)
    h = np.maximum(h, 0)
    h = pool(h, (3, 3), (2, 2), ceil=True)  # 12 -> 6 (floor would give 5)
    h = lrn(h, 3, 0.5, 0.75, 1.0)  # OpenCV ignores Caffe's k (keeps 1), so the fixture uses the default
    h = conv(h, W["conv2"][0], W["conv2"][1], pad=(1, 1, 1, 1), group=2)
    h = np.where(h > 0, h, h * W["prelu2"][0].reshape(1, -1, 1, 1))
    a, b = h[:, :3], h[:, 3:]
    sa, tb = sigmoid(a), np.tanh(b)
    s = 0.5 * sa - 2 * tb
    p = sa * tb
    p = np.where(p > 0, p, 0.7 * (np.exp(p) - 1))
    d = deconv(s, W["deconv"][0], W["deconv"][1], stride=(2, 2))  # 6 -> 12
    d2 = pool(d, (3, 3), (2, 2), mode="ave", ceil=True)  # 12 -> 6, last window clipped
    cat = np.concatenate([d2, p], axis=1) if d2.shape[2:] == p.shape[2:] else None
    assert cat is not None, (d2.shape, p.shape)
    fc = cat.reshape(1, -1) @ W["fc"][0].T + W["fc"][1]
    ref = softmax(fc)
    name = "caffe_cnn"
    with open(os.path.join(OUT, name + ".prototxt"), "w") as f:
        f.write(proto)
    # The caffemodel: the same layers in binary, with blobs (V2 `layer` = 100).
    types = {"data": "Input", "conv1": "Convolution", "bn1": "BatchNorm", "scale1": "Scale", "conv2": "Convolution", "prelu2": "PReLU", "deconv": "Deconvolution", "fc": "InnerProduct"}
    net = pstr(1, "md_caffe_cnn")
    for lname, blobs in W.items():
        body = pstr(1, lname) + pstr(2, types[lname]) + b"".join(pmsg(7, blob(bb)) for bb in blobs)
        net += pmsg(100, body)
    with open(os.path.join(OUT, name + ".caffemodel"), "wb") as f:
        f.write(net)
    cvnet = cv2.dnn.readNetFromCaffe(os.path.join(OUT, name + ".prototxt"), os.path.join(OUT, name + ".caffemodel"))
    cvnet.setInput(x)
    got = cvnet.forward()
    agree(ref, got, name)
    save(name + ".caffemodel", {"outputs": [flat(got)], "library": lib, "tensors": {"conv1.weight": flat(W["conv1"][0])}}, x, extra=[name + ".prototxt"])

    # --- V1 network, caffemodel only (net-level input + input_dim, enum layer types, legacy blob dims)
    w1, b1 = r(4, 2, 3, 3), r(4)
    w2, b2 = r(3, 4 * 3 * 3), r(3)
    net = pstr(1, "md_caffe_v1") + pstr(3, "data") + b"".join(pint(4, v) for v in (1, 2, 7, 7))
    def v1(name, typ, bottoms, tops, extra=b"", blobs=()):
        body = b"".join(pstr(2, bb) for bb in bottoms) + b"".join(pstr(3, t) for t in tops) + pstr(4, name) + pint(5, typ) + extra
        body += b"".join(pmsg(6, blob(bb, legacy=True)) for bb in blobs)
        return pmsg(2, body)
    net += v1("conv", 4, ["data"], ["conv"], pmsg(10, pint(1, 4) + pint(4, 3)), [w1, b1])
    net += v1("relu", 18, ["conv"], ["conv"], pmsg(30, pfloat(1, 0.1)))
    net += v1("pool", 17, ["conv"], ["pool"], pmsg(19, pint(1, 0) + pint(2, 2) + pint(3, 2)))
    net += v1("ip", 14, ["pool"], ["ip"], pmsg(17, pint(1, 3)), [w2.reshape(1, 1, 3, 36), b2])
    net += v1("prob", 20, ["ip"], ["prob"])
    name = "caffe_v1"
    with open(os.path.join(OUT, name + ".caffemodel"), "wb") as f:
        f.write(net)
    v1proto = """name: "md_caffe_v1"
input: "data"
input_dim: 1 input_dim: 2 input_dim: 7 input_dim: 7
layers { name: "conv" type: CONVOLUTION bottom: "data" top: "conv" convolution_param { num_output: 4 kernel_size: 3 } }
layers { name: "relu" type: RELU bottom: "conv" top: "conv" relu_param { negative_slope: 0.1 } }
layers { name: "pool" type: POOLING bottom: "conv" top: "pool" pooling_param { pool: MAX kernel_size: 2 stride: 2 } }
layers { name: "ip" type: INNER_PRODUCT bottom: "pool" top: "ip" inner_product_param { num_output: 3 } }
layers { name: "prob" type: SOFTMAX bottom: "ip" top: "prob" }
"""
    pt = os.path.join(WORK, "caffe_v1_cv2.prototxt")
    with open(pt, "w") as f:
        f.write(v1proto)
    x = rng.standard_normal((1, 2, 7, 7)).astype(np.float32)
    h = conv(x, w1, b1)
    h = np.where(h > 0, h, 0.1 * h)
    h = pool(h, (2, 2), (2, 2), ceil=True)  # 5 -> 3 with ceil
    ref = softmax(h.reshape(1, -1) @ w2.T + b2)
    cvnet = cv2.dnn.readNetFromCaffe(pt, os.path.join(OUT, name + ".caffemodel"))
    cvnet.setInput(x)
    got = cvnet.forward()
    agree(ref, got, name)
    save(name + ".caffemodel", {"outputs": [flat(got)], "library": lib, "tensors": {"conv.weight": flat(w1)}}, x)


# ------------------------------------------------------------ Darknet
def darknet_models():
    import cv2
    lib = "fixture (NumPy) + opencv %s readNetFromDarknet on every layer before [yolo]" % cv2.__version__
    leaky = lambda x: np.where(x > 0, x, 0.1 * x)
    mish = lambda x: x * np.tanh(np.log1p(np.exp(x)))
    swish = lambda x: x * sigmoid(x)

    def write(name, cfg, layers, major=0, minor=2):
        with open(os.path.join(OUT, name + ".cfg"), "w") as f:
            f.write(cfg)
        with open(os.path.join(OUT, name + ".weights"), "wb") as f:
            f.write(struct.pack("<iii", major, minor, 0))
            f.write(struct.pack("<Q", 1234) if major * 10 + minor >= 2 else struct.pack("<I", 1234))
            for arrs in layers:
                for a in arrs:
                    f.write(np.asarray(a, "<f4").tobytes())

    def convp(n, c, k, bn):
        p = {"b": rng.standard_normal(n).astype(np.float32) * 0.3, "w": rng.standard_normal((n, c, k, k)).astype(np.float32) * 0.4}
        if bn:
            p.update(s=(rng.standard_normal(n) * 0.3 + 1).astype(np.float32), m=(rng.standard_normal(n) * 0.2).astype(np.float32), v=(np.abs(rng.standard_normal(n)) + 0.5).astype(np.float32))
        return p

    # Batch norm: darknet (AlexeyAB blas.c) divides by sqrt(var + 1e-5); OpenCV's importer uses
    # 1e-6. The saved reference follows darknet; OpenCV is checked against the 1e-6 variant.
    EPS = [1e-5]

    def apply(x, p, stride=1, pad=0):
        y = conv(x, p["w"], None if "s" in p else p["b"], stride=(stride, stride), pad=(pad,) * 4)
        if "s" in p:
            y = (y - p["m"].reshape(1, -1, 1, 1)) / np.sqrt(p["v"].reshape(1, -1, 1, 1) + EPS[0]) * p["s"].reshape(1, -1, 1, 1) + p["b"].reshape(1, -1, 1, 1)
        return y

    def order(p):
        return [p["b"], p["s"], p["m"], p["v"], p["w"]] if "s" in p else [p["b"], p["w"]]

    cfg = """[net]
batch=1
width=16
height=16
channels=3

# 0
[convolutional]
batch_normalize=1
filters=8
size=3
stride=1
pad=1
activation=leaky

[maxpool]
size=2
stride=2

[convolutional]
batch_normalize=1
filters=16
size=3
stride=1
pad=1
activation=mish

[convolutional]
filters=8
size=1
stride=1
pad=1
activation=swish

[route]
layers=-1,-3

[convolutional]
batch_normalize=1
filters=16
size=3
stride=1
pad=1
activation=leaky

[shortcut]
from=-2
activation=linear

[maxpool]
size=2
stride=1

[route]
layers=-1
groups=2
group_id=1

[upsample]
stride=2

[convolutional]
size=1
stride=1
pad=1
filters=18
activation=linear

[yolo]
mask=0,1,2
anchors=2,3, 4,5, 6,7
classes=1
num=3
"""
    P = [convp(8, 3, 3, True), convp(16, 8, 3, True), convp(8, 16, 1, False), convp(16, 16, 3, True), convp(18, 8, 1, False)]
    write("darknet_yolo", cfg, [order(p) for p in P])
    x = rng.standard_normal((1, 3, 16, 16)).astype(np.float32)

    def chain(eps):
        EPS[0] = eps
        L = []
        L.append(leaky(apply(x, P[0], pad=1)))
        L.append(pool(L[0], (2, 2), (2, 2), pad=(0, 0, 1, 1)))
        L.append(mish(apply(L[1], P[1], pad=1)))
        L.append(swish(apply(L[2], P[2], pad=0)))
        L.append(np.concatenate([L[3], L[1]], axis=1))
        L.append(leaky(apply(L[4], P[3], pad=1)))
        L.append(L[5] + L[4])
        L.append(pool(L[6], (2, 2), (1, 1), pad=(0, 0, 1, 1)))
        L.append(L[7][:, 8:16])
        L.append(L[8].repeat(2, axis=2).repeat(2, axis=3))
        L.append(apply(L[9], P[4], pad=0))
        return L

    L_cv = chain(1e-6)
    L = chain(1e-5)
    y = L[10].copy()
    for a in range(3):
        for k in (0, 1, 4, 5):
            y[:, a * 6 + k] = sigmoid(y[:, a * 6 + k])
    net = cv2.dnn.readNetFromDarknet(os.path.join(OUT, "darknet_yolo.cfg"), os.path.join(OUT, "darknet_yolo.weights"))
    names = list(net.getLayerNames())
    net.setInput(x)
    # OpenCV names layers by darknet index; take the last layer before the yolo head of each index.
    outs = dict(zip(names, net.forward(names)))
    # (OpenCV names a layer's activation after the next index.)
    cv_names = ["leaky_1", "pool_1", "mish_3", "swish_4", "concat_4", "leaky_6", "shortcut_6", "pool_7", "slice_8", "upsample_9", "conv_10"]
    checked = 0
    for i, (want, n) in enumerate(zip(L_cv, cv_names)):
        agree(want, outs[n], "darknet_yolo layer %d (%s)" % (i, n))
        checked += 1
    assert checked >= 8, (checked, names)
    save("darknet_yolo.cfg", {"outputs": [flat(y)], "library": lib, "tensors": {"conv_0.weight": flat(P[0]["w"]), "conv_0.bn_variance": flat(P[0]["v"])}}, x, extra=["darknet_yolo.weights"])

    # Classifier: connected (with batch norm), avgpool, dropout, softmax; old 4-byte `seen` header.
    cfg2 = """[net]
width=8
height=8
channels=2

[convolutional]
batch_normalize=1
filters=6
size=3
stride=2
pad=1
activation=logistic

[avgpool]

[connected]
output=5
activation=leaky

[dropout]
probability=.5

[softmax]
groups=1
"""
    c0 = convp(6, 2, 3, True)
    fw, fb = rng.standard_normal((5, 6)).astype(np.float32), rng.standard_normal(5).astype(np.float32)
    write("darknet_cls", cfg2, [order(c0), [fb, fw]], major=0, minor=1)
    x = rng.standard_normal((1, 2, 8, 8)).astype(np.float32)

    def cls(eps):
        EPS[0] = eps
        h = sigmoid(apply(x, c0, stride=2, pad=1))
        h = h.mean(axis=(2, 3))
        h = leaky(h @ fw.T + fb)
        return softmax(h)
    net = cv2.dnn.readNetFromDarknet(os.path.join(OUT, "darknet_cls.cfg"), os.path.join(OUT, "darknet_cls.weights"))
    net.setInput(x)
    got = net.forward()
    agree(cls(1e-6), got, "darknet_cls")
    save("darknet_cls.cfg", {"outputs": [flat(cls(1e-5))], "library": lib}, x, extra=["darknet_cls.weights"])


# ------------------------------------------------------------ NCNN
NCNN_TYPES = {"Input": 16, "Convolution": 6, "Pooling": 21, "ConvolutionDepthWise": 42, "BatchNorm": 2, "HardSwish": 67, "Split": 33, "BinaryOp": 40,
              "Interp": 50, "InnerProduct": 15, "Softmax": 32, "Sigmoid": 30, "Concat": 5, "Deconvolution": 8, "Eltwise": 10, "Clip": 54, "Reshape": 27, "Flatten": 14}


def ncnn_models():
    import ncnn
    lib = "ncnn %s (python bindings)" % getattr(ncnn, "__version__", "?")
    f32 = lambda *s: (rng.standard_normal(s) * 0.4).astype(np.float32)
    # (type, name, bottoms, tops, params{id: value or list}, weights [(kind, array)])
    W = {"c1": f32(8, 3, 3, 3), "c1b": f32(8), "dw": f32(8, 1, 3, 3), "dwb": f32(8), "bn": [np.abs(f32(8)) + 0.5, f32(8), np.abs(f32(8)) + 0.5, f32(8)],
         "c2": f32(8, 8, 1, 1), "c2b": f32(8), "de": f32(4, 8, 2, 2), "deb": f32(4), "fc": f32(4, 16), "fcb": f32(4)}
    # The table-quantised weights take 16 levels.
    levels = np.linspace(-1, 1, 256).astype(np.float32)
    idx = rng.integers(0, 256, W["dw"].size).astype(np.uint8)
    W["dw"] = levels[idx].reshape(W["dw"].shape)
    W["c1"] = W["c1"].astype(np.float16).astype(np.float32)
    layers = [
        ("Input", "data", [], ["data"], {0: 10, 1: 10, 2: 3}, []),
        ("Convolution", "conv1", ["data"], ["c1"], {0: 8, 1: 3, 4: 1, 5: 1, 6: 216, 9: 1}, [("fp16", W["c1"]), ("raw", W["c1b"])]),
        ("Pooling", "pool1", ["c1"], ["p1"], {0: 0, 1: 3, 2: 2}, []),
        ("ConvolutionDepthWise", "dw", ["p1"], ["dw"], {0: 8, 1: 3, 4: 1, 5: 1, 6: 72, 7: 8}, [("table", (levels, idx)), ("raw", W["dwb"])]),
        ("BatchNorm", "bn", ["dw"], ["bn"], {0: 8, 1: 0.001}, [("raw", a) for a in W["bn"]]),
        ("HardSwish", "hs", ["bn"], ["hs"], {0: 0.2, 1: 0.5}, []),
        ("Split", "sp", ["hs"], ["s1", "s2"], {}, []),
        ("Convolution", "conv2", ["s1"], ["c2"], {0: 8, 1: 1, 5: 1, 6: 64, 9: 2, 10: [0.1]}, [("zero", W["c2"]), ("raw", W["c2b"])]),
        ("BinaryOp", "add", ["c2", "s2"], ["ad"], {0: 0}, []),
        ("Sigmoid", "sig", ["ad"], ["sg"], {}, []),
        ("Deconvolution", "de", ["sg"], ["de"], {0: 4, 1: 2, 3: 2, 5: 1, 6: 128}, [("c056", W["de"]), ("raw", W["deb"])]),
        ("Interp", "up", ["de"], ["up"], {0: 1, 1: 0.5, 2: 0.5}, []),
        ("Pooling", "gp", ["up"], ["g"], {0: 1, 1: 2, 2: 2, 5: 1}, []),
        ("Flatten", "fl", ["g"], ["fl"], {}, []),
        ("InnerProduct", "fc", ["fl"], ["fc"], {0: 4, 1: 1, 2: 64}, [("zero", W["fc"]), ("raw", W["fcb"])]),
        ("Softmax", "prob", ["fc"], ["prob"], {0: 0}, []),
    ]
    blobs = []
    for l in layers:
        for t in l[3]:
            blobs.append(t)

    def text_value(v):
        return ("%.9g" % v if "." in ("%.9g" % v) or "e" in ("%.9g" % v) else "%.9g.0" % v) if isinstance(v, float) else str(v)

    lines = ["7767517", "%d %d" % (len(layers), len(blobs))]
    for t, n, b, o, p, _ in layers:
        ps = []
        for k, v in p.items():
            if isinstance(v, list):
                ps.append("%d=%d,%s" % (-23300 - k, len(v), ",".join(text_value(float(x)) for x in v)))
            else:
                ps.append("%d=%s" % (k, text_value(v)))
        lines.append(" ".join([t.ljust(20), n.ljust(10), str(len(b)), str(len(o))] + b + o + ps))
    with open(os.path.join(OUT, "ncnn_cnn.param"), "w") as f:
        f.write("\n".join(lines) + "\n")
    binp = struct.pack("<iii", 7767517, len(layers), len(blobs))
    for t, n, b, o, p, _ in layers:
        binp += struct.pack("<iii", NCNN_TYPES[t], len(b), len(o)) + b"".join(struct.pack("<i", blobs.index(x)) for x in b + o)
        for k, v in p.items():
            if isinstance(v, list):
                binp += struct.pack("<ii", -23300 - k, len(v)) + b"".join(struct.pack("<f", x) for x in v)
            elif isinstance(v, float):
                binp += struct.pack("<if", k, v)
            else:
                binp += struct.pack("<ii", k, v)
        binp += struct.pack("<i", -233)
    with open(os.path.join(OUT, "ncnn_cnnb.param.bin"), "wb") as f:
        f.write(binp)
    pad4 = lambda b: b + b"\0" * (-len(b) % 4)
    data = b""
    for l in layers:
        for kind, a in l[5]:
            if kind == "raw":
                data += np.asarray(a, "<f4").tobytes()
            elif kind == "zero":
                data += b"\0\0\0\0" + np.asarray(a, "<f4").tobytes()
            elif kind == "c056":
                data += struct.pack("<I", 0x0002C056) + np.asarray(a, "<f4").tobytes()
            elif kind == "fp16":
                data += struct.pack("<I", 0x01306B47) + pad4(np.asarray(a, "<f2").tobytes())
            elif kind == "table":
                table, ix = a
                data += struct.pack("<I", 0x00000101) + np.asarray(table, "<f4").tobytes() + pad4(ix.tobytes())
    for n in ("ncnn_cnn.bin", "ncnn_cnnb.bin"):
        with open(os.path.join(OUT, n), "wb") as f:
            f.write(data)
    x = rng.standard_normal((3, 10, 10)).astype(np.float32)

    def run(binary):
        net = ncnn.Net()
        for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic", "use_bf16_storage", "use_winograd_convolution", "use_sgemm_convolution", "use_packing_layout"):
            if hasattr(net.opt, k):
                setattr(net.opt, k, False)
        if binary:
            assert net.load_param_bin(os.path.join(OUT, "ncnn_cnnb.param.bin")) == 0
            assert net.load_model(os.path.join(OUT, "ncnn_cnnb.bin")) == 0
        else:
            assert net.load_param(os.path.join(OUT, "ncnn_cnn.param")) == 0
            assert net.load_model(os.path.join(OUT, "ncnn_cnn.bin")) == 0
        ex = net.create_extractor()
        if binary:
            ex.input(0, ncnn.Mat(x))
            r, out = ex.extract(blobs.index("prob"))
        else:
            ex.input("data", ncnn.Mat(x))
            r, out = ex.extract("prob")
        assert r == 0
        return np.array(out).copy()

    a, b = run(False), run(True)
    agree(b, a, "ncnn text vs binary param")
    tensors = {"conv1.weight": flat(W["c1"]), "dw.weight": flat(W["dw"]), "de.weight": flat(W["de"])}
    save("ncnn_cnn.param", {"outputs": [flat(a)], "library": lib, "tensors": tensors}, x[None], extra=["ncnn_cnn.bin"])
    # A binary param has no names: layers are "<Type>_<index>".
    tb = {"Convolution_1.weight": tensors["conv1.weight"], "ConvolutionDepthWise_3.weight": tensors["dw.weight"], "Deconvolution_10.weight": tensors["de.weight"]}
    save("ncnn_cnnb.param.bin", {"outputs": [flat(b)], "library": lib, "tensors": tb}, x[None], extra=["ncnn_cnnb.bin"])


# ------------------------------------------------------------ MNN (converted from ONNX by MNNConvert)
FORMATS_PY = os.path.join(HERE, "../../native/.work/formats/venv/bin/python")  # torch + onnx


def mnn_export(path):
    """Run in the formats venv (torch, onnx): write a small CNN as ONNX."""
    import torch, torch.nn as nn
    torch.manual_seed(0)

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1 = nn.Conv2d(3, 8, 3, padding=1); s.bn = nn.BatchNorm2d(8); s.c2 = nn.Conv2d(8, 8, 3, padding=1, groups=8)
            s.c3 = nn.Conv2d(8, 6, 1); s.pr = nn.PReLU(6); s.c4 = nn.Conv2d(12, 6, 3, stride=2, padding=1); s.fc = nn.Linear(6, 4)

        def forward(s, x):
            x = torch.relu(s.bn(s.c1(x)))
            x = nn.functional.max_pool2d(x, 2)
            x = nn.functional.relu6(s.c2(x))
            y = torch.sigmoid(s.c3(x)) + x[:, :6]
            z = nn.functional.leaky_relu(nn.functional.avg_pool2d(s.pr(y), 3, 1, 1), 0.2)
            u = nn.functional.interpolate(nn.functional.max_pool2d(z, 2), scale_factor=2, mode="nearest")
            x = torch.tanh(s.c4(torch.cat([z, u], 1)))
            x = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
            return torch.softmax(s.fc(x), 1)
    m = M().eval()
    with torch.no_grad():
        m.bn.running_mean.uniform_(-0.2, 0.2); m.bn.running_var.uniform_(0.5, 1.5)
    torch.onnx.export(m, torch.randn(1, 3, 12, 12), path, opset_version=13, dynamo=False, input_names=["data"], output_names=["prob"])


def mnn_models():
    import subprocess, MNN
    onnx_path = os.path.join(WORK, "mnn_cnn.onnx")
    subprocess.run([FORMATS_PY, os.path.abspath(__file__), "mnn_export", onnx_path], check=True, capture_output=True)
    out = os.path.join(OUT, "mnn_cnn.mnn")
    conv = os.path.join(os.path.dirname(sys.executable), "mnnconvert")
    r = subprocess.run([conv, "-f", "ONNX", "--modelFile", onnx_path, "--MNNModel", out, "--bizCode", "ModelDive"], capture_output=True, text=True)
    assert os.path.exists(out), r.stdout + r.stderr
    version = MNN.version() if hasattr(MNN, "version") else "?"
    x = rng.standard_normal((1, 3, 12, 12)).astype(np.float32)
    interp = MNN.Interpreter(out)
    session = interp.createSession()
    inp = interp.getSessionInput(session)
    tmp = MNN.Tensor((1, 3, 12, 12), MNN.Halide_Type_Float, x, MNN.Tensor_DimensionType_Caffe)
    inp.copyFrom(tmp)
    interp.runSession(session)
    o = interp.getSessionOutput(session)
    host = MNN.Tensor(o.getShape(), MNN.Halide_Type_Float, np.zeros(o.getShape(), np.float32), MNN.Tensor_DimensionType_Caffe)
    o.copyToHostTensor(host)
    got = np.array(host.getData(), np.float32).reshape(-1)
    save("mnn_cnn.mnn", {"outputs": [flat(got)], "library": "MNN %s (MNNConvert from ONNX, Interpreter)" % version}, x)


# ------------------------------------------------------------ PaddlePaddle
def paddle_models():
    # Run with native/.work/formats5/pd26 (paddlepaddle 2.6.2): Paddle 3 saves PIR JSON by default,
    # and its legacy static mode fails on several activations.
    import paddle
    import paddle.nn as nn
    import paddle.nn.functional as F
    from paddle.static import InputSpec
    paddle.seed(3)
    lib = "paddlepaddle %s (paddle.inference)" % paddle.__version__

    class Net(nn.Layer):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2D(3, 8, 3, padding=1)
            self.bn = nn.BatchNorm2D(8)
            self.dw = nn.Conv2D(8, 8, 3, padding=1, groups=8)
            self.c2 = nn.Conv2D(16, 6, 1)
            self.fc = nn.Linear(6 * 3 * 3, 5)

        def forward(self, x):
            x = paddle.nn.functional.relu(self.bn(self.c1(x)))
            x = paddle.nn.functional.max_pool2d(x, 2, 2)
            y = paddle.nn.functional.hardswish(self.dw(x))
            z = paddle.nn.functional.hardsigmoid(x) * 0.5 + paddle.nn.functional.relu6(y)
            x = paddle.concat([paddle.nn.functional.swish(z), paddle.tanh(y)], axis=1)
            x = paddle.nn.functional.sigmoid(self.c2(x))
            x = paddle.nn.functional.avg_pool2d(x, 2, 2)
            a, b = paddle.split(x, 2, axis=1)
            x = paddle.concat([b, a], axis=1)
            x = paddle.flatten(x, 1)
            x = paddle.nn.functional.gelu(self.fc(x))
            return paddle.nn.functional.softmax(x, -1)
    m = Net()
    m.eval()
    with paddle.no_grad():
        m.bn._mean.set_value(paddle.uniform([8], min=-0.2, max=0.2))
        m.bn._variance.set_value(paddle.uniform([8], min=0.5, max=1.5))
    prefix = os.path.join(OUT, "paddle_cnn")
    paddle.jit.save(m, prefix, input_spec=[InputSpec([1, 3, 12, 12], "float32", "x")])
    assert os.path.exists(prefix + ".pdmodel"), os.listdir(OUT)
    paddle.save(m.state_dict(), os.path.join(OUT, "paddle_state.pdparams"))
    x = rng.standard_normal((1, 3, 12, 12)).astype(np.float32)
    from paddle import inference
    cfg = inference.Config(prefix + ".pdmodel", prefix + ".pdiparams")
    cfg.disable_gpu()
    if hasattr(cfg, "switch_ir_optim"):
        cfg.switch_ir_optim(False)
    pred = inference.create_predictor(cfg)
    h = pred.get_input_handle(pred.get_input_names()[0])
    h.copy_from_cpu(x)
    pred.run()
    got = pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()
    ref = m(paddle.to_tensor(x)).numpy()
    agree(got, ref, "paddle inference vs dygraph")
    sd = m.state_dict()
    tensors = {k: flat(v.numpy()) for k, v in list(sd.items())[:2]}
    names = {p.name: k for k, p in m.named_parameters()}
    first = m.c1.weight
    save("paddle_cnn.pdmodel", {"outputs": [flat(got)], "library": lib, "tensors": {first.name: flat(first.numpy())}}, x, extra=["paddle_cnn.pdiparams"])
    save("paddle_state.pdparams", {"library": "paddlepaddle %s (paddle.save)" % paddle.__version__, "tensors": tensors})
    del names


def paddle_pir_models():
    """Paddle 3.x (native/.work/formats5/venv, paddlepaddle 3.3): the same network saved as a PIR
    JSON program + .pdiparams; reference from paddle.inference on the PIR program."""
    import paddle
    from paddle.static import InputSpec
    paddle.seed(3)
    lib = "paddlepaddle %s (paddle.inference, PIR)" % paddle.__version__
    nn = paddle.nn

    class Net(nn.Layer):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2D(3, 8, 3, padding=1)
            self.bn = nn.BatchNorm2D(8)
            self.dw = nn.Conv2D(8, 8, 3, padding=1, groups=8)
            self.c2 = nn.Conv2D(16, 6, 1)
            self.fc = nn.Linear(6 * 3 * 3, 5)

        def forward(self, x):
            x = paddle.nn.functional.relu(self.bn(self.c1(x)))
            x = paddle.nn.functional.max_pool2d(x, 2, 2)
            y = paddle.nn.functional.hardswish(self.dw(x))
            z = paddle.nn.functional.hardsigmoid(x) * 0.5 + paddle.nn.functional.relu6(y)
            x = paddle.concat([paddle.nn.functional.swish(z), paddle.tanh(y)], axis=1)
            x = paddle.nn.functional.sigmoid(self.c2(x))
            x = paddle.nn.functional.avg_pool2d(x, 2, 2)
            a, b = paddle.split(x, 2, axis=1)
            x = paddle.concat([b, a], axis=1)
            x = paddle.flatten(x, 1)
            x = paddle.nn.functional.gelu(self.fc(x))
            return paddle.nn.functional.softmax(x, -1)
    m = Net()
    m.eval()
    with paddle.no_grad():
        m.bn._mean.set_value(paddle.uniform([8], min=-0.2, max=0.2))
        m.bn._variance.set_value(paddle.uniform([8], min=0.5, max=1.5))
    prefix = os.path.join(OUT, "paddle_pir")
    paddle.jit.save(m, prefix, input_spec=[InputSpec([1, 3, 12, 12], "float32", "x")])
    assert os.path.exists(prefix + ".json"), os.listdir(OUT)
    x = rng.standard_normal((1, 3, 12, 12)).astype(np.float32)
    from paddle import inference
    cfg = inference.Config(prefix + ".json", prefix + ".pdiparams")
    cfg.disable_gpu()
    pred = inference.create_predictor(cfg)
    h = pred.get_input_handle(pred.get_input_names()[0])
    h.copy_from_cpu(x)
    pred.run()
    got = pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()
    ref = m(paddle.to_tensor(x)).numpy()
    agree(got, ref, "paddle inference (PIR) vs dygraph")
    first = m.c1.weight
    save("paddle_pir.json", {"outputs": [flat(got)], "library": lib, "tensors": {first.name: flat(first.numpy())}}, x, extra=["paddle_pir.pdiparams"])


# ------------------------------------------------------------ MXNet (fixture only)
def mxnet_models():
    lib = "fixture only (no MXNet build for arm64; NumPy reference, file layout from src/ndarray/ndarray.cc)"
    f32 = lambda *s: (rng.standard_normal(s) * 0.4).astype(np.float32)

    def nd(a, magic):
        a = np.asarray(a, np.float32)
        if magic == "legacy":  # u32 ndim, u32 dims
            head = struct.pack("<I", a.ndim) + b"".join(struct.pack("<I", d) for d in a.shape)
        elif magic == "v1":
            head = struct.pack("<Ii", 0xF993FAC8, a.ndim) + b"".join(struct.pack("<q", d) for d in a.shape)
        else:
            head = struct.pack("<Iii", 0xF993FAC9 if magic == "v2" else 0xF993FACA, 0, a.ndim) + b"".join(struct.pack("<q", d) for d in a.shape)
        return head + struct.pack("<iii", 1, 0, 0) + a.tobytes()

    def params(path, items):
        out = struct.pack("<QQQ", 0x112, 0, len(items))
        out += b"".join(nd(a, m) for _, a, m in items)
        out += struct.pack("<Q", len(items))
        for n, _, _ in items:
            out += struct.pack("<Q", len(n)) + n.encode()
        with open(path, "wb") as f:
            f.write(out)

    W = {"conv0_weight": f32(8, 3, 3, 3), "conv0_bias": f32(8), "bn0_gamma": f32(8) + 1, "bn0_beta": f32(8), "bn0_moving_mean": f32(8) * 0.3, "bn0_moving_var": np.abs(f32(8)) + 0.5,
         "conv1_weight": f32(8, 1, 3, 3), "bn1_gamma": f32(8) + 1, "bn1_beta": f32(8), "bn1_moving_mean": f32(8) * 0.3, "bn1_moving_var": np.abs(f32(8)) + 0.5,
         "fc0_weight": f32(4, 16), "fc0_bias": f32(4)}
    nodes, index = [], {}

    def var(name, shape=None):
        n = {"op": "null", "name": name, "inputs": []}
        if shape:
            n["attrs"] = {"__shape__": str(tuple(shape))}
        index[name] = len(nodes)
        nodes.append(n)

    def op(kind, name, inputs, **attrs):
        for i in inputs:
            if i not in index:
                var(i)
        index[name] = len(nodes)
        nodes.append({"op": kind, "name": name, "attrs": {k: str(v) for k, v in attrs.items()}, "inputs": [[index[i], 0, 0] for i in inputs]})
    var("data", (1, 3, 8, 8))
    op("Convolution", "conv0", ["data", "conv0_weight", "conv0_bias"], kernel=(3, 3), pad=(1, 1), num_filter=8)
    op("BatchNorm", "bn0", ["conv0", "bn0_gamma", "bn0_beta", "bn0_moving_mean", "bn0_moving_var"], eps=1e-5, fix_gamma=False)
    op("Activation", "relu0", ["bn0"], act_type="relu")
    op("Pooling", "pool0", ["relu0"], kernel=(3, 3), stride=(2, 2), pool_type="max", pooling_convention="full")
    op("Convolution", "conv1", ["pool0", "conv1_weight"], kernel=(3, 3), pad=(1, 1), num_filter=8, num_group=8, no_bias=True)
    op("BatchNorm", "bn1", ["conv1", "bn1_gamma", "bn1_beta", "bn1_moving_mean", "bn1_moving_var"])
    op("LeakyReLU", "lrelu1", ["bn1"], act_type="leaky", slope=0.1)
    op("elemwise_add", "add1", ["lrelu1", "pool0"])
    op("_mul_scalar", "mul1", ["add1"], scalar=0.5)
    op("Activation", "sig1", ["mul1"], act_type="sigmoid")
    op("Concat", "cat1", ["sig1", "mul1"], dim=1)
    op("Pooling", "gpool", ["cat1"], kernel=(1, 1), pool_type="avg", global_pool=True)
    op("Flatten", "flat", ["gpool"])
    op("Dropout", "drop", ["flat"], p=0.5)
    op("FullyConnected", "fc0", ["drop", "fc0_weight", "fc0_bias"], num_hidden=4)
    op("softmax", "prob", ["fc0"], axis=-1)
    sym = {"nodes": nodes, "arg_nodes": [i for i, n in enumerate(nodes) if n["op"] == "null"], "node_row_ptr": list(range(len(nodes) + 1)), "heads": [[index["prob"], 0, 0]], "attrs": {"mxnet_version": ["int", 10901]}}
    with open(os.path.join(OUT, "mx_cnn-symbol.json"), "w") as f:
        json.dump(sym, f, indent=2)
    kinds = ["v2", "v1", "legacy", "v3"]
    items = [(("aux:" if "moving" in k else "arg:") + k, v, kinds[i % 4]) for i, (k, v) in enumerate(W.items())]
    params(os.path.join(OUT, "mx_cnn-0000.params"), items)
    x = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
    bn = lambda h, g, b, m, v, eps: (h - m.reshape(1, -1, 1, 1)) / np.sqrt(v.reshape(1, -1, 1, 1) + eps) * g.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)
    h = conv(x, W["conv0_weight"], W["conv0_bias"], pad=(1, 1, 1, 1))
    h = np.maximum(bn(h, W["bn0_gamma"], W["bn0_beta"], W["bn0_moving_mean"], W["bn0_moving_var"], 1e-5), 0)
    p0 = pool(h, (3, 3), (2, 2), ceil=True)  # "full" convention: 8 -> 4
    h = conv(p0, W["conv1_weight"], pad=(1, 1, 1, 1), group=8)
    h = bn(h, np.ones(8), W["bn1_beta"], W["bn1_moving_mean"], W["bn1_moving_var"], 1e-3)  # fix_gamma defaults to True, eps to 1e-3
    h = np.where(h > 0, h, 0.1 * h)
    m1 = (h + p0) * 0.5
    c = np.concatenate([sigmoid(m1), m1], axis=1)
    g = c.mean(axis=(2, 3))
    ref = softmax(g @ W["fc0_weight"].T + W["fc0_bias"], axis=-1)
    save("mx_cnn-symbol.json", {"outputs": [flat(ref)], "library": lib, "tensors": {"conv0_weight": flat(W["conv0_weight"]), "bn0_moving_var": flat(W["bn0_moving_var"]), "conv1_weight": flat(W["conv1_weight"])}}, x, extra=["mx_cnn-0000.params"])


# ------------------------------------------------------------ TensorFlow text SavedModel
def tfpbtxt_models():
    """Run with native/.work/formats3/venv (tensorflow): a SavedModel written as saved_model.pbtxt
    (protobuf text format, converted by google.protobuf.text_format from the binary one)."""
    import tensorflow as tf
    from google.protobuf import text_format
    from tensorflow.core.protobuf import saved_model_pb2
    src = os.path.join(OUT, "tf_mixer_savedmodel")
    dst = os.path.join(OUT, "tf_mixer_pbtxt")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    sm = saved_model_pb2.SavedModel()
    with open(os.path.join(dst, "saved_model.pb"), "rb") as f:
        sm.ParseFromString(f.read())
    os.remove(os.path.join(dst, "saved_model.pb"))
    with open(os.path.join(dst, "saved_model.pbtxt"), "w") as f:
        f.write(text_format.MessageToString(sm))
    # TensorFlow itself loads the text form: its outputs are the reference.
    exp = json.load(open(src + ".expected.json"))
    x = np.loadtxt(src + ".input.csv", delimiter=",").astype(np.float32)
    m = tf.saved_model.load(dst)
    fn = m.signatures["serving_default"]
    spec = list(fn.structured_input_signature[1].values())[0]
    y = fn(tf.constant(x.reshape([-1] + list(spec.shape[1:]))))
    got = [flat(v.numpy()) for _, v in sorted(y.items())]
    agree(got[0], exp["outputs"][0], "tf_mixer_pbtxt vs binary SavedModel")
    shutil.copy(src + ".input.csv", dst + ".input.csv")
    with open(dst + ".expected.json", "w") as f:
        json.dump({"model": "tf_mixer_pbtxt", "outputs": got, "library": "tensorflow %s (loads saved_model.pbtxt)" % tf.__version__}, f)
    fx = os.path.join(FIX, "tf_mixer_pbtxt")
    shutil.rmtree(fx, ignore_errors=True)
    shutil.copytree(dst, fx)
    for e in (".input.csv", ".expected.json"):
        shutil.copy(dst + e, FIX)


if __name__ == "__main__":
    if sys.argv[1:2] == ["mnn_export"]:
        mnn_export(sys.argv[2])
        sys.exit(0)
    want = sys.argv[1:] or ["caffe", "darknet", "ncnn", "mnn", "mxnet", "paddle"]
    for w in want:
        print("==", w)
        globals()[w + "_models"]()
