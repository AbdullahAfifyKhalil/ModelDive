"""Write small TensorFlow, Core ML and OpenVINO models with their libraries' own outputs.

Run with native/.work/formats3/venv (tensorflow, keras, coremltools, openvino, onnx):
    venv/bin/python make_formats3.py [tf] [coreml] [openvino]

Writes into ./formats/ (same layout as make_formats.py): each model (file or folder), NAME.input.csv
and NAME.expected.json {"model": path, "tensors": {...}, "outputs": [[...]], "library": "..."}.
Models under 200 KB are copied to native/crates/core/tests/fixtures/ (folders too).
"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "formats")
FIX = os.path.join(HERE, "../../native/crates/core/tests/fixtures")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(11)


def size_of(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def save(name, expected, inp=None, fixture=True, extra=()):
    """`name` is the model file or folder in OUT; `extra` lists sibling files that belong to it."""
    if inp is not None:
        np.savetxt(os.path.join(OUT, name + ".input.csv"), np.asarray(inp, dtype=np.float64).reshape(1, -1), delimiter=",", fmt="%.9g")
    expected.setdefault("model", name)
    with open(os.path.join(OUT, name + ".expected.json"), "w") as f:
        json.dump(expected, f)
    if not fixture:
        return
    parts = [name, *extra]
    if sum(size_of(os.path.join(OUT, p)) for p in parts) >= 200_000:
        print("  (not a fixture: too large)", name)
        return
    for fn in os.listdir(OUT):
        if fn in parts or fn.startswith(name + "."):
            p = os.path.join(OUT, fn)
            dst = os.path.join(FIX, fn)
            if os.path.isdir(p):
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(p, dst)
            else:
                shutil.copy(p, FIX)


def flat(a):
    return [float(v) for v in np.asarray(a, dtype=np.float64).reshape(-1)]


# ---------------------------------------------------------------- TensorFlow
def tf_models():
    import tensorflow as tf
    import keras
    lib = "tensorflow %s" % tf.__version__
    keras.utils.set_random_seed(3)

    # A CNN through Keras export: functions, variables, StatefulPartitionedCall, NHWC ops.
    inp = keras.Input((12, 12, 3), batch_size=1)
    h = keras.layers.Conv2D(6, 3, padding="same", activation="relu")(inp)
    h = keras.layers.BatchNormalization()(h)
    h = keras.layers.DepthwiseConv2D(3, padding="valid")(h)
    h = keras.layers.ReLU(max_value=6.0)(h)
    h = keras.layers.MaxPooling2D(2)(h)
    h = keras.layers.Conv2D(5, 1, strides=1, activation="elu")(h)
    h = keras.layers.AveragePooling2D(2, padding="same")(h)
    h = keras.layers.GlobalAveragePooling2D()(h)
    h = keras.layers.Dense(4, activation="softmax")(h)
    cnn = keras.Model(inp, h)
    bn = cnn.layers[2]
    bn.set_weights([w + rng.normal(0, 0.3, w.shape).astype(np.float32) for w in bn.get_weights()[:2]] + [rng.normal(0, 0.2, bn.get_weights()[2].shape).astype(np.float32), rng.uniform(0.5, 1.5, bn.get_weights()[3].shape).astype(np.float32)])
    path = os.path.join(OUT, "tf_cnn_savedmodel")
    shutil.rmtree(path, ignore_errors=True)
    cnn.export(path)
    x = rng.normal(0, 1, (1, 12, 12, 3)).astype(np.float32)
    loaded = tf.saved_model.load(path)
    y = loaded.serve(tf.constant(x)).numpy()
    kernel = cnn.layers[1].get_weights()[0]
    save("tf_cnn_savedmodel", {"outputs": [flat(y)], "library": lib, "tensor_values": {"conv_kernel_first": flat(kernel.reshape(-1)[:16])}}, x)

    # An MLP in a tf.Module with a mix of shape ops, saved with a signature.
    class Mixer(tf.Module):
        def __init__(self):
            super().__init__()
            self.w1 = tf.Variable(rng.normal(0, 0.4, (10, 16)).astype(np.float32), name="w1")
            self.b1 = tf.Variable(rng.normal(0, 0.1, (16,)).astype(np.float32), name="b1")
            self.w2 = tf.Variable(rng.normal(0, 0.4, (6, 6)).astype(np.float32), name="w2")
            self.e = tf.Variable(rng.normal(0, 0.4, (6, 3)).astype(np.float32), name="e")

        @tf.function(input_signature=[tf.TensorSpec([2, 10], tf.float32, name="x")])
        def __call__(self, x):
            h = tf.nn.bias_add(tf.matmul(x, self.w1), self.b1)
            h = tf.nn.gelu(h, approximate=False) + tf.nn.selu(h) * 0.1 + tf.nn.leaky_relu(h, 0.3) - tf.sigmoid(h) / 2.0
            h = tf.reshape(h, [2, 4, 4])
            h = tf.transpose(h, [0, 2, 1])
            h = tf.concat([h, tf.tanh(h)], axis=2)
            h = h[:, 1:3, ::2]
            h = tf.reduce_mean(h, axis=1)
            h = tf.pad(h, [[0, 0], [1, 1]])
            p = tf.stack([h, h * 2.0], axis=0)
            a, b = tf.unstack(p, axis=0)
            h = tf.matmul(a + b, self.w2)
            h = tf.einsum("bi,ij->bj", h, self.e)
            h = tf.expand_dims(h, 1)
            h = tf.squeeze(h, [1])
            g = tf.gather(h, [2, 0], axis=1)
            return {"logits": tf.nn.softmax(h), "picked": tf.cast(g, tf.float32), "shape": tf.cast(tf.shape(h), tf.float32)}

    m = Mixer()
    path = os.path.join(OUT, "tf_mixer_savedmodel")
    shutil.rmtree(path, ignore_errors=True)
    tf.saved_model.save(m, path, signatures={"serving_default": m.__call__})
    x = rng.normal(0, 1, (2, 10)).astype(np.float32)
    loaded_mix = tf.saved_model.load(path)
    sig = loaded_mix.signatures["serving_default"]
    r = sig(x=tf.constant(x))
    save("tf_mixer_savedmodel", {"outputs": [flat(r[k]) for k in sorted(r.keys())], "output_names": sorted(r.keys()), "library": lib, "tensors": {}}, x)

    # The same Mixer as a frozen GraphDef (.pb): weights are Const nodes.
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    frozen = convert_variables_to_constants_v2(m.__call__.get_concrete_function())
    with open(os.path.join(OUT, "tf_mixer_frozen.pb"), "wb") as f:
        f.write(frozen.graph.as_graph_def().SerializeToString())
    out = frozen(tf.constant(x))
    keys = sorted(r.keys())
    # Structured outputs of the frozen function come back in the dict order of the signature.
    outs = out if isinstance(out, (list, tuple)) else [out]
    names = [t.name for t in frozen.outputs]
    save("tf_mixer_frozen.pb", {"outputs": [flat(o) for o in outs], "output_names": names, "library": lib, "tensors": {"MatMul": flat(m.w1.numpy())}}, x)

    # A small unrolled LSTM and GRU (Keras export), and a functional model with two inputs.
    keras.utils.set_random_seed(5)
    s = keras.Input((5, 4), batch_size=1)
    q = keras.layers.LSTM(6, return_sequences=True, unroll=True)(s)
    q = keras.layers.GRU(5, unroll=True, reset_after=True)(q)
    q = keras.layers.Dense(3)(q)
    rnn = keras.Model(s, q)
    path = os.path.join(OUT, "tf_rnn_savedmodel")
    shutil.rmtree(path, ignore_errors=True)
    rnn.export(path)
    x = rng.normal(0, 1, (1, 5, 4)).astype(np.float32)
    loaded_rnn = tf.saved_model.load(path)
    y = loaded_rnn.serve(tf.constant(x)).numpy()
    save("tf_rnn_savedmodel", {"outputs": [flat(y)], "library": lib}, x)

    # The same layers NOT unrolled: tf.while_loop bodies with TensorLists (While -> Loop).
    keras.utils.set_random_seed(6)
    s = keras.Input((5, 4), batch_size=1)
    q = keras.layers.LSTM(6, return_sequences=True)(s)
    q = keras.layers.GRU(5)(q)
    q = keras.layers.Dense(3)(q)
    loop = keras.Model(s, q)
    path = os.path.join(OUT, "tf_rnn_loop_savedmodel")
    shutil.rmtree(path, ignore_errors=True)
    loop.export(path)
    x = rng.normal(0, 1, (1, 5, 4)).astype(np.float32)
    loaded_loop = tf.saved_model.load(path)
    save("tf_rnn_loop_savedmodel", {"outputs": [flat(loaded_loop.serve(tf.constant(x)).numpy())], "library": lib}, x)

    # Ops: transposed convolution, symmetric mirror padding, gather with batch_dims, tf.cond.
    class Ops(tf.Module):
        def __init__(self):
            super().__init__()
            self.k = tf.Variable(rng.normal(0, 0.4, (3, 3, 4, 2)).astype(np.float32), name="deconv")
            self.k2 = tf.Variable(rng.normal(0, 0.4, (2, 2, 3, 4)).astype(np.float32), name="deconv_valid")

        @tf.function(input_signature=[tf.TensorSpec([1, 5, 5, 2], tf.float32, name="x")])
        def __call__(self, x):
            d = tf.nn.conv2d_transpose(x, self.k, [1, 10, 10, 4], strides=2, padding="SAME")
            d = tf.nn.conv2d_transpose(tf.nn.relu(d), self.k2, [1, 11, 11, 3], strides=1, padding="VALID")
            p = tf.pad(d, [[0, 0], [2, 1], [1, 2], [0, 0]], mode="SYMMETRIC")
            r = tf.pad(d, [[0, 0], [1, 1], [2, 0], [0, 0]], mode="REFLECT")
            t = tf.reshape(p[:, :4, :4, :], [4, 4, 3])
            g = tf.gather(t, tf.constant([[2, 0], [1, 1], [0, 3], [3, 2]]), axis=1, batch_dims=1)
            s = tf.reduce_sum(g)
            c = tf.cond(s > 0.0, lambda: g * 2.0 + 1.0, lambda: g - 3.0)
            return {"cond": c, "reflect": tf.reduce_mean(r, axis=[1, 2])}

    om = Ops()
    path = os.path.join(OUT, "tf_ops_savedmodel")
    shutil.rmtree(path, ignore_errors=True)
    tf.saved_model.save(om, path, signatures={"serving_default": om.__call__})
    x = rng.normal(0, 1, (1, 5, 5, 2)).astype(np.float32)
    r = tf.saved_model.load(path).signatures["serving_default"](x=tf.constant(x))
    save("tf_ops_savedmodel", {"outputs": [flat(r[k]) for k in sorted(r.keys())], "output_names": sorted(r.keys()), "library": lib}, x)

    # Checkpoints: TF2 object-based and TF1 name-based (both tensor bundles).
    ck = tf.train.Checkpoint(dense=tf.Variable(rng.normal(0, 1, (3, 4)).astype(np.float32)), step=tf.Variable(7, dtype=tf.int64), half=tf.Variable(np.arange(6, dtype=np.float16).reshape(2, 3)))
    prefix = ck.write(os.path.join(OUT, "tf2_ckpt", "ckpt"))
    for fn in os.listdir(os.path.join(OUT, "tf2_ckpt")):
        shutil.copy(os.path.join(OUT, "tf2_ckpt", fn), os.path.join(OUT, "tf2." + fn))
    save("tf2.ckpt.index", {"tensors": {"dense": flat(ck.dense.numpy()), "step": [7.0], "half": flat(ck.half.numpy())}, "library": lib}, extra=["tf2.ckpt.data-00000-of-00001"])
    g = tf.Graph()
    with g.as_default():
        v1 = tf.compat.v1.get_variable("layer/kernel", initializer=rng.normal(0, 1, (4, 2)).astype(np.float32))
        v2 = tf.compat.v1.get_variable("layer/bias", initializer=np.array([0.5, -1.5], np.float32))
        saver = tf.compat.v1.train.Saver()
        with tf.compat.v1.Session() as sess:
            sess.run(tf.compat.v1.global_variables_initializer())
            saver.save(sess, os.path.join(OUT, "tf1_ckpt", "model.ckpt"), write_meta_graph=False)
            vals = sess.run([v1, v2])
    for fn in os.listdir(os.path.join(OUT, "tf1_ckpt")):
        if fn.startswith("model.ckpt"):
            shutil.copy(os.path.join(OUT, "tf1_ckpt", fn), os.path.join(OUT, "tf1_" + fn))
    save("tf1_model.ckpt.index", {"tensors": {"layer/kernel": flat(vals[0]), "layer/bias": flat(vals[1])}, "library": lib}, extra=["tf1_model.ckpt.data-00000-of-00001"])


# ---------------------------------------------------------------- Keras (checked in real Keras)
def keras_models():
    import tensorflow as tf
    import keras
    lib = "keras %s (tensorflow %s)" % (keras.__version__, tf.__version__)
    # The older fixtures' references came from a NumPy re-implementation: re-check them in Keras.
    for name in ["keras_cnn.h5", "keras_func.keras"]:
        p = os.path.join(FIX, name)
        if not os.path.exists(p):
            continue
        try:
            m = keras.models.load_model(p, compile=False)
        except Exception as e:  # noqa: BLE001
            print("  %s: real Keras does not load this hand-built file: %s" % (name, str(e)[:120]))
            continue
        x = np.loadtxt(p + ".input.csv", delimiter=",").astype(np.float32).reshape([1] + list(m.inputs[0].shape[1:]))
        y = m(x)
        ys = y if isinstance(y, (list, tuple)) else [y]
        exp = json.load(open(p + ".expected.json"))
        worst = max(float(np.abs(np.asarray(a).reshape(-1) - np.asarray(b)).max()) for a, b in zip(ys, exp["outputs"]))
        print("  %s: stored reference vs real Keras max |d| %.2e" % (name, worst))
        exp["outputs"] = [flat(v) for v in ys]
        exp["library"] = lib
        with open(p + ".expected.json", "w") as f:
            json.dump(exp, f)
    # Keras 3 layers in common use, in one functional model.
    keras.utils.set_random_seed(9)
    img = keras.Input((8, 8, 3), name="image")
    h = keras.layers.Conv2D(4, 3, padding="same")(img)
    h = keras.layers.BatchNormalization()(h)
    h = keras.layers.Activation("swish")(h)
    h = keras.layers.MaxPooling2D(2)(h)
    h2 = keras.layers.Conv2D(4, 1, activation="gelu")(h)
    h = keras.layers.Add()([h, h2])
    h = keras.layers.AveragePooling2D(2)(h)
    h = keras.layers.Flatten()(h)
    h = keras.layers.Dense(6, activation="tanh")(h)
    tok = keras.Input((5,), dtype="int32", name="tokens")
    e = keras.layers.Embedding(11, 6)(tok)
    e = keras.layers.LayerNormalization()(e)
    a = keras.layers.MultiHeadAttention(num_heads=2, key_dim=3)(e, e)
    s = keras.layers.LSTM(6, return_sequences=True)(a)
    s = keras.layers.GRU(6)(s)
    c = keras.layers.Concatenate()([h, s])
    c = keras.layers.Dense(4)(c)
    c = keras.layers.LeakyReLU(0.2)(c)
    c = keras.layers.Softmax()(c)
    model = keras.Model([img, tok], c)
    bn = model.layers[2]
    path = os.path.join(OUT, "keras3_layers.keras")
    model.save(path)
    xi = rng.normal(0, 1, (1, 8, 8, 3)).astype(np.float32)
    xt = rng.integers(0, 11, (1, 5)).astype(np.int32)
    y = model([xi, xt])
    np.savetxt(os.path.join(OUT, "keras3_layers.keras.input.csv"), np.concatenate([xi.reshape(-1), xt.reshape(-1).astype(np.float32)]).reshape(1, -1), delimiter=",", fmt="%.9g")
    save("keras3_layers.keras", {"outputs": [flat(y)], "library": lib})


# ---------------------------------------------------------------- Core ML
def coreml_models():
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    lib = "coremltools %s" % ct.__version__

    # ML Program (.mlpackage) built with the MIL builder: a small CNN + MLP.
    w1 = rng.normal(0, 0.4, (6, 3, 3, 3)).astype(np.float32)
    b1 = rng.normal(0, 0.1, (6,)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, (6,)).astype(np.float32)
    beta = rng.normal(0, 0.1, (6,)).astype(np.float32)
    mean = rng.normal(0, 0.1, (6,)).astype(np.float32)
    var = rng.uniform(0.5, 1.5, (6,)).astype(np.float32)
    wl = rng.normal(0, 0.3, (4, 6)).astype(np.float32)
    bl = rng.normal(0, 0.1, (4,)).astype(np.float32)
    lnw = rng.uniform(0.5, 1.5, (4,)).astype(np.float32)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, 10, 10))])
    def prog(x):
        h = mb.conv(x=x, weight=w1, bias=b1, strides=[1, 1], pad_type="custom", pad=[1, 1, 1, 1])
        h = mb.batch_norm(x=h, mean=mean, variance=var, gamma=gamma, beta=beta, epsilon=1e-5)
        h = mb.relu(x=h)
        h = mb.max_pool(x=h, kernel_sizes=[2, 2], strides=[2, 2], pad_type="valid")
        h = mb.avg_pool(x=h, kernel_sizes=[2, 2], strides=[1, 1], pad_type="same", exclude_padding_from_average=True)
        h = mb.silu(x=h)
        h = mb.reduce_mean(x=h, axes=[2, 3], keep_dims=False)
        h = mb.linear(x=h, weight=wl, bias=bl)
        h = mb.layer_norm(x=h, axes=[-1], gamma=lnw, epsilon=1e-5)
        h = mb.gelu(x=h, mode="EXACT")
        h2 = mb.mul(x=h, y=2.0)
        h = mb.concat(values=[h, mb.tanh(x=h2)], axis=1)
        h = mb.reshape(x=h, shape=[1, 2, 4])
        h = mb.transpose(x=h, perm=[0, 2, 1])
        h = mb.slice_by_index(x=h, begin=[0, 1, 0], end=[1, 4, 2])
        h = mb.reshape(x=h, shape=[1, 6])
        h = mb.sub(x=h, y=mb.real_div(x=h, y=3.0))
        h = mb.add(x=mb.sigmoid(x=h), y=h)
        return mb.softmax(x=h, axis=-1, name="probs")

    model = ct.convert(prog, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS13)
    model.author = "ModelDive tests"
    model.license = "MIT"
    model.short_description = "A small CNN built with the MIL builder"
    path = os.path.join(OUT, "coreml_cnn.mlpackage")
    shutil.rmtree(path, ignore_errors=True)
    model.save(path)
    x = rng.normal(0, 1, (1, 3, 10, 10)).astype(np.float32)
    in_name = list(model.input_description)[0]
    y = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY).predict({in_name: x})
    save("coreml_cnn.mlpackage", {"outputs": [flat(y["probs"])], "library": lib, "tensors": {}}, x)

    # MIL matmul MLP with fp16 weights stored in the blob file (cast back to fp32).
    wa = rng.normal(0, 0.3, (8, 5)).astype(np.float32)

    @mb.program(input_specs=[mb.TensorSpec(shape=(2, 8))])
    def prog2(x):
        w = mb.const(val=wa.astype(np.float16))
        w = mb.cast(x=w, dtype="fp32")
        h = mb.matmul(x=x, y=w)
        h = mb.tanh(x=h)
        return mb.reduce_mean(x=h, axes=[1], keep_dims=True, name="out")

    m2 = ct.convert(prog2, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS13)
    path = os.path.join(OUT, "coreml_mlp.mlpackage")
    shutil.rmtree(path, ignore_errors=True)
    m2.save(path)
    x = rng.normal(0, 1, (2, 8)).astype(np.float32)
    in_name = list(m2.input_description)[0]
    y = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY).predict({in_name: x})
    save("coreml_mlp.mlpackage", {"outputs": [flat(y["out"])], "library": lib}, x)

    # A TensorFlow SavedModel converted by coremltools (TF 2.21 is newer than it was tested with).
    try:
        import tensorflow as tf
        d = os.path.join(OUT, "tf_cnn_savedmodel")
        conv = ct.convert(d, source="tensorflow", convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS13)
        path = os.path.join(OUT, "coreml_from_tf_cnn.mlpackage")
        shutil.rmtree(path, ignore_errors=True)
        conv.save(path)
        x = rng.normal(0, 1, (1, 12, 12, 3)).astype(np.float32)
        in_name = list(conv.input_description)[0]
        out = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY).predict({in_name: x})
        save("coreml_from_tf_cnn.mlpackage", {"outputs": [flat(out[k]) for k in sorted(out)], "library": lib + " (converted from TF)"}, x, fixture=False)
    except Exception as e:  # noqa: BLE001
        print("  coremltools could not convert the TF SavedModel:", str(e)[:200])

    # NeuralNetwork (.mlmodel) via the builder: inner product, conv, activations, softmax.
    from coremltools.models.neural_network import NeuralNetworkBuilder
    from coremltools.models import datatypes
    b = NeuralNetworkBuilder([("image", datatypes.Array(3, 6, 6))], [("probs", None)], disable_rank5_shape_mapping=False)
    wc = rng.normal(0, 0.4, (4, 3, 3, 3)).astype(np.float32)
    b.add_convolution("conv", kernel_channels=3, output_channels=4, height=3, width=3, stride_height=1, stride_width=1, border_mode="same", groups=1, W=wc.transpose(2, 3, 1, 0), b=rng.normal(0, 0.1, 4).astype(np.float32), has_bias=True, input_name="image", output_name="c")
    b.add_activation("relu", "RELU", "c", "r")
    b.add_pooling("pool", 2, 2, 2, 2, layer_type="MAX", padding_type="VALID", input_name="r", output_name="p")
    b.add_flatten("flat", 0, "p", "f")
    wi = rng.normal(0, 0.3, (5, 36)).astype(np.float32)
    b.add_inner_product("fc", W=wi, b=rng.normal(0, 0.1, 5).astype(np.float32), input_channels=36, output_channels=5, has_bias=True, input_name="f", output_name="fc")
    b.add_activation("lrelu", "LEAKYRELU", "fc", "lr", params=[0.2])
    b.add_softmax("sm", "lr", "probs")
    spec = b.spec
    spec.description.metadata.author = "ModelDive tests"
    spec.description.metadata.license = "BSD"
    nn_model = ct.models.MLModel(spec, compute_units=ct.ComputeUnit.CPU_ONLY)
    path = os.path.join(OUT, "coreml_nn.mlmodel")
    nn_model.save(path)
    x = rng.normal(0, 1, (3, 6, 6)).astype(np.float32)
    y = nn_model.predict({"image": x})
    save("coreml_nn.mlmodel", {"outputs": [flat(y["probs"])], "library": lib, "tensors": {}}, x)

    # NeuralNetwork layers: deconvolution, asymmetric padding, permute, slice.
    b = NeuralNetworkBuilder([("image", datatypes.Array(2, 5, 5))], [("out", None)], disable_rank5_shape_mapping=False)
    wd = rng.normal(0, 0.4, (3, 3, 3, 2)).astype(np.float32)  # (H, W, C_out / groups, C_in) in the builder
    b.add_convolution("deconv", kernel_channels=2, output_channels=3, height=3, width=3, stride_height=2, stride_width=2, border_mode="valid", groups=1, W=wd, b=rng.normal(0, 0.1, 3).astype(np.float32), has_bias=True, is_deconv=True, output_shape=[11, 11], input_name="image", output_name="d")
    b.add_padding("pad", left=2, right=0, top=1, bottom=3, value=0.5, input_name="d", output_name="pd")
    b.add_permute("perm", dim=(0, 1, 3, 2), input_name="pd", output_name="pm")
    b.add_slice("slice", "pm", "sl", axis="height", start_index=1, end_index=-1, stride=2)
    b.add_slice("slice2", "sl", "out", axis="channel", start_index=0, end_index=2, stride=1)
    nl = ct.models.MLModel(b.spec, compute_units=ct.ComputeUnit.CPU_ONLY)
    path = os.path.join(OUT, "coreml_layers.mlmodel")
    nl.save(path)
    x = rng.normal(0, 1, (2, 5, 5)).astype(np.float32)
    save("coreml_layers.mlmodel", {"outputs": [flat(nl.predict({"image": x})["out"])], "library": lib}, x)

    # An embedding lookup (NeuralNetwork) on token ids.
    b = NeuralNetworkBuilder([("ids", datatypes.Array(1))], [("emb", None)], disable_rank5_shape_mapping=False)
    we = rng.normal(0, 1, (4, 7)).astype(np.float32)
    b.add_embedding("embed", W=we, b=rng.normal(0, 0.1, 4).astype(np.float32), input_dim=7, output_channels=4, has_bias=True, input_name="ids", output_name="emb")
    ne = ct.models.MLModel(b.spec, compute_units=ct.ComputeUnit.CPU_ONLY)
    path = os.path.join(OUT, "coreml_embed.mlmodel")
    ne.save(path)
    ids = np.array([5.0], np.float32)
    save("coreml_embed.mlmodel", {"outputs": [flat(ne.predict({"ids": ids})["emb"])], "library": lib}, ids)

    # Palettised weights (4-bit LUT): constexpr_lut_to_dense, for iOS 16 and iOS 18 programs.
    import coremltools.optimize.coreml as cto
    wp = rng.normal(0, 0.3, (16, 12)).astype(np.float32)
    for tag, target in [("ios16", ct.target.iOS16), ("ios18", ct.target.iOS18)]:
        @mb.program(input_specs=[mb.TensorSpec(shape=(2, 12))], opset_version=target)
        def progp(x):
            return mb.linear(x=x, weight=wp, name="out")
        mp = ct.convert(progp, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=target)
        cfg = cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(nbits=4, mode="uniform", weight_threshold=1))
        mp = cto.palettize_weights(mp, cfg)
        path = os.path.join(OUT, "coreml_lut_%s.mlpackage" % tag)
        shutil.rmtree(path, ignore_errors=True)
        mp.save(path)
        x = rng.normal(0, 1, (2, 12)).astype(np.float32)
        y = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY).predict({list(mp.input_description)[0]: x})
        save("coreml_lut_%s.mlpackage" % tag, {"outputs": [flat(y["out"])], "library": lib + " (palettize_weights 4-bit)"}, x)

    # Tree ensemble regressor and a GLM classifier, plus a pipeline (scaler -> GLM regressor).
    from coremltools.models.tree_ensemble import TreeEnsembleRegressor
    tb = TreeEnsembleRegressor(features=[("x", datatypes.Array(3))], target="y")
    tb.set_default_prediction_value(0.5)
    tb.add_branch_node(0, 0, 0, 0.1, "BranchOnValueLessThanEqual", 1, 2)
    tb.add_branch_node(0, 2, 2, -0.3, "BranchOnValueGreaterThan", 3, 4)
    tb.add_leaf_node(0, 1, 1.25)
    tb.add_leaf_node(0, 3, -0.75)
    tb.add_leaf_node(0, 4, 2.0)
    tb.add_branch_node(1, 0, 1, 0.4, "BranchOnValueLessThan", 1, 2)
    tb.add_leaf_node(1, 1, 0.3)
    tb.add_leaf_node(1, 2, -0.2)
    tree = ct.models.MLModel(tb.spec)
    path = os.path.join(OUT, "coreml_trees.mlmodel")
    tree.save(path)
    X = rng.normal(0, 1, (12, 3)).astype(np.float32)
    ys = [float(tree.predict({"x": r.astype(np.float64)})["y"]) for r in X]
    np.savetxt(os.path.join(OUT, "coreml_trees.mlmodel.rows.csv"), X, delimiter=",", fmt="%.9g")
    save("coreml_trees.mlmodel", {"outputs": [ys], "library": lib, "command": "predict"})

    from coremltools.proto import Model_pb2
    spec = Model_pb2.Model()
    spec.specificationVersion = 1
    i = spec.description.input.add()
    i.name = "x"
    i.type.multiArrayType.shape.append(3)
    i.type.multiArrayType.dataType = Model_pb2.ArrayFeatureType.DOUBLE
    o = spec.description.output.add()
    o.name = "y"
    o.type.doubleType.MergeFromString(b"")
    spec.description.predictedFeatureName = "y"
    glm = spec.glmRegressor
    wv = glm.weights.add()
    wv.value.extend([0.5, -1.25, 2.0])
    glm.offset.append(0.75)
    path = os.path.join(OUT, "coreml_glm.mlmodel")
    g_model = ct.models.MLModel(spec)
    g_model.save(path)
    ys = [float(g_model.predict({"x": r.astype(np.float64)})["y"]) for r in X]
    np.savetxt(os.path.join(OUT, "coreml_glm.mlmodel.rows.csv"), X, delimiter=",", fmt="%.9g")
    save("coreml_glm.mlmodel", {"outputs": [ys], "library": lib, "command": "predict"})


# ---------------------------------------------------------------- OpenVINO
def openvino_models():
    import openvino as ov
    import openvino.opset13 as ops
    lib = "openvino %s" % ov.__version__
    core = ov.Core()

    def emit(name, model, x, fixture=True):
        xml = os.path.join(OUT, name + ".xml")
        ov.save_model(model, xml, compress_to_fp16=False)
        compiled = core.compile_model(xml, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        res = compiled([x])
        outs = [flat(res[o]) for o in compiled.outputs]
        save(name + ".xml", {"outputs": outs, "library": lib}, x, fixture=fixture, extra=[name + ".bin"])

    # Built from opset 13 nodes: a CNN with the common layers.
    p = ops.parameter([1, 3, 10, 10], ov.Type.f32, name="image")
    w = ops.constant(rng.normal(0, 0.4, (6, 3, 3, 3)).astype(np.float32))
    h = ops.convolution(p, w, [1, 1], [1, 1], [1, 1], [1, 1])
    h = ops.add(h, ops.constant(rng.normal(0, 0.1, (1, 6, 1, 1)).astype(np.float32)))
    h = ops.relu(h)
    gw = ops.constant(rng.normal(0, 0.4, (6, 1, 1, 3, 3)).astype(np.float32))
    h = ops.group_convolution(h, gw, [1, 1], [0, 0], [0, 0], [1, 1])
    h = ops.clamp(h, 0.0, 6.0)
    h = ops.max_pool(h, [2, 2], [1, 1], [0, 0], [0, 0], [2, 2]).output(0)
    h = ops.prelu(h, ops.constant(np.full((6,), 0.1, np.float32)))
    h = ops.avg_pool(h, [1, 1], [1, 1], [1, 1], [2, 2], True)
    h = ops.hswish(h)
    h = ops.reduce_mean(h, ops.constant(np.array([2, 3], np.int64)), False)
    h = ops.matmul(h, ops.constant(rng.normal(0, 0.4, (6, 4)).astype(np.float32)), False, False)
    h = ops.multiply(ops.gelu(h, "erf"), ops.constant(np.float32(1.5)))
    h = ops.subtract(ops.swish(h), ops.sigmoid(h))
    h = ops.divide(h, ops.constant(np.float32(2.0)))
    h = ops.softmax(ops.tanh(h), 1)
    emit("ov_cnn", ov.Model([h], [p], "ov_cnn"), rng.normal(0, 1, (1, 3, 10, 10)).astype(np.float32))

    # Shape ops: reshape, transpose, concat, strided slice, squeeze/unsqueeze, gather, interpolate.
    p = ops.parameter([1, 2, 4, 4], ov.Type.f32, name="x")
    a = ops.reshape(p, ops.constant(np.array([1, 2, 16], np.int64)), False)
    a = ops.transpose(a, ops.constant(np.array([0, 2, 1], np.int64)))
    a = ops.concat([a, ops.exp(ops.negative(a))], 2)
    a = ops.strided_slice(a, ops.constant(np.array([0, 1, 0], np.int64)), ops.constant(np.array([1, 15, 4], np.int64)), ops.constant(np.array([1, 2, 1], np.int64)), [0, 0, 0], [0, 0, 0])
    a = ops.unsqueeze(a, ops.constant(np.array([0], np.int64)))
    a = ops.squeeze(a, ops.constant(np.array([0], np.int64)))
    a = ops.gather(a, ops.constant(np.array([3, 0, 1], np.int64)), ops.constant(np.int64(2)))
    up = ops.interpolate(p, ops.constant(np.array([8, 8], np.int64)), "linear", "sizes", axes=ops.constant(np.array([2, 3], np.int64)), coordinate_transformation_mode="half_pixel")
    upr = ops.reduce_mean(up, ops.constant(np.array([1, 2, 3], np.int64)), True)
    cv = ops.convert(ops.multiply(a, ops.constant(np.float32(3.0))), "i32")
    cv = ops.convert(cv, "f32")
    fq = ops.fake_quantize(a, ops.constant(np.float32(-1.0)), ops.constant(np.float32(1.0)), ops.constant(np.float32(-1.0)), ops.constant(np.float32(1.0)), 16)
    emit("ov_shapes", ov.Model([a, upr, cv, fq], [p], "ov_shapes"), rng.normal(0, 1, (1, 2, 4, 4)).astype(np.float32))

    # Converted from TensorFlow SavedModels written by tf_models (NHWC graphs).
    for src in ["tf_cnn_savedmodel", "tf_mixer_savedmodel"]:
        d = os.path.join(OUT, src)
        if os.path.isdir(d):
            try:
                model = ov.convert_model(d)
                shape = list(model.inputs[0].get_partial_shape().get_min_shape())
                shape = [v if v > 0 else 1 for v in shape]
                emit("ov_from_" + src.replace("_savedmodel", ""), model, rng.normal(0, 1, shape).astype(np.float32), fixture=False)
            except Exception as e:  # noqa: BLE001
                print("  convert failed", src, e)

    # Converted from the existing ONNX test models (ov.convert_model reads ONNX).
    # Packed low-bit constants: int4 weight compression (u4 weights, u4 zero points, f32 scales),
    # an i4 constant and a u1 mask, each Convert-ed to f32.
    x = rng.normal(0, 1, (2, 8)).astype(np.float32)
    p = ops.parameter([2, 8], np.float32, name="x")
    wq = rng.integers(0, 16, (6, 8))
    w = ops.convert(ops.constant(wq.astype(np.uint8), dtype=ov.Type.u4), np.float32)
    zp = ops.convert(ops.constant(np.full((6, 1), 8, np.uint8), dtype=ov.Type.u4), np.float32)
    sc = ops.constant(rng.uniform(0.01, 0.1, (6, 1)).astype(np.float32))
    wf = ops.multiply(ops.subtract(w, zp), sc)
    h = ops.matmul(p, wf, False, True)
    i4 = ops.convert(ops.constant(rng.integers(-8, 8, (6,)).astype(np.int8), dtype=ov.Type.i4), np.float32)
    m = ops.convert(ops.constant(rng.integers(0, 2, (6,)).astype(np.uint8), dtype=ov.Type.u1), np.float32)
    h = ops.add(ops.multiply(h, m), ops.multiply(i4, ops.constant(np.float32(0.1))))
    emit("ov_lowbit", ov.Model([ops.result(h)], [p], "lowbit"), x)

    # LSTMSequence (forward), as OpenVINO's ONNX frontend would make it.
    T, I, H = 4, 3, 5
    x = rng.normal(0, 1, (1, T, I)).astype(np.float32)
    p = ops.parameter([1, T, I], np.float32, name="x")
    h0 = ops.constant(np.zeros((1, 1, H), np.float32))
    c0 = ops.constant(np.zeros((1, 1, H), np.float32))
    lens = ops.constant(np.array([T], np.int32))
    W = ops.constant(rng.normal(0, 0.4, (1, 4 * H, I)).astype(np.float32))
    R = ops.constant(rng.normal(0, 0.4, (1, 4 * H, H)).astype(np.float32))
    B = ops.constant(rng.normal(0, 0.1, (1, 4 * H)).astype(np.float32))
    seq = ops.lstm_sequence(p, h0, c0, lens, W, R, B, H, "forward")
    emit("ov_lstmseq", ov.Model([ops.result(seq.output(0)), ops.result(seq.output(1))], [p], "lstmseq"), x)

    for src in ["mlp_digits", "cnn_digits", "gru_wave", "conv1d_wave"]:
        onnx_path = os.path.join(HERE, src + ".onnx")
        if not os.path.exists(onnx_path):
            continue
        try:
            model = ov.convert_model(onnx_path)
        except Exception as e:  # noqa: BLE001
            print("  convert failed", src, e)
            continue
        ps = model.inputs[0].get_partial_shape()
        if ps.is_dynamic:
            fixed = [1 if i == 0 else 16 for i in range(ps.rank.get_length())]
            fixed = [d.get_length() if d.is_static else fixed[i] for i, d in enumerate(ps)]
            model.reshape({model.inputs[0]: fixed})
        shape = list(model.inputs[0].get_shape())
        x = rng.uniform(0, 1, shape).astype(np.float32)
        emit("ov_" + src, model, x, fixture=False)


# ---------------------------------------------------------------- tensor checks
def tensor_checks():
    """Add "tensors" (values as each library reads them) to the expected files written above."""
    def add(name, tensors):
        p = os.path.join(OUT, name + ".expected.json")
        e = json.load(open(p))
        e.setdefault("tensors", {}).update(tensors)
        json.dump(e, open(p, "w"))
        fx = os.path.join(FIX, name + ".expected.json")
        if os.path.exists(fx):
            shutil.copy(p, fx)
        print("  tensors", name, list(tensors)[:4])

    import tensorflow as tf
    for name in ["tf_cnn_savedmodel", "tf_rnn_savedmodel", "tf_mixer_savedmodel"]:
        loaded = tf.saved_model.load(os.path.join(OUT, name))
        vs = {}
        variables = loaded.variables if hasattr(loaded, "variables") else [getattr(loaded, k) for k in ("w1", "b1", "w2", "e")]
        for v in variables:
            n = v.name.split(":")[0]
            vs.setdefault(n, flat(v.numpy())[:64])
        add(name, dict(list(vs.items())[:6]))
    import coremltools as ct
    spec = ct.models.MLModel(os.path.join(OUT, "coreml_nn.mlmodel")).get_spec()
    layers = spec.neuralNetwork.layers
    add("coreml_nn.mlmodel", {"conv/weights": [float(v) for v in layers[0].convolution.weights.floatValue][:64], "fc/weights": [float(v) for v in layers[4].innerProduct.weights.floatValue][:64]})
    from coremltools.converters.mil.frontend.milproto.load import load as mil_load
    for pkg in ["coreml_mlp.mlpackage", "coreml_cnn.mlpackage"]:
        m = ct.models.MLModel(os.path.join(OUT, pkg))
        prog = mil_load(m.get_spec(), specification_version=m.get_spec().specificationVersion, file_weights_dir=m.weights_dir)
        got = {}
        for op in prog.functions["main"].operations:
            if op.op_type == "const" and op.outputs[0].val is not None:
                val = np.asarray(op.outputs[0].val)
                if val.dtype.kind == "f" and val.size > 16:
                    got[op.outputs[0].name] = flat(val.astype(np.float32))[:64]
        add(pkg, got)


def tensor_checks_ov():
    """OpenVINO's own reading of the IR constants (a separate process: TF + OpenVINO together crash)."""
    def add(name, tensors):
        p = os.path.join(OUT, name + ".expected.json")
        e = json.load(open(p))
        e.setdefault("tensors", {}).update(tensors)
        json.dump(e, open(p, "w"))
        fx = os.path.join(FIX, name + ".expected.json")
        if os.path.exists(fx):
            shutil.copy(p, fx)
        print("  tensors", name, list(tensors)[:4])

    import openvino as ov
    core = ov.Core()
    for name in ["ov_cnn", "ov_shapes"]:
        model = core.read_model(os.path.join(OUT, name + ".xml"))
        got = {}
        for op in model.get_ordered_ops():
            if op.get_type_name() == "Constant":
                d = op.get_data()
                if d.dtype.kind == "f" and d.size > 16:
                    got[op.get_friendly_name()] = flat(d.astype(np.float32))[:64]
        add(name + ".xml", got)


def coreml_rnn_models():
    """Round twelve: NeuralNetwork LSTM (uni, bi, peepholes), GRU, and sparse ML Program weights."""
    import coremltools as ct
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder
    from coremltools.converters.mil import Builder as mb
    r = np.random.default_rng(12)
    lib = "coremltools %s" % ct.__version__
    I, H, S = 3, 4, 5
    W = lambda *s: r.normal(0, 0.5, s).astype(np.float32)

    def run(name, b, out):
        m = ct.models.MLModel(b.spec, compute_units=ct.ComputeUnit.CPU_ONLY)
        m.save(os.path.join(OUT, name))
        x = r.normal(0, 1, (S, 1, I, 1, 1)).astype(np.float32)
        y = m.predict({"x": x})[out]
        save(name, {"outputs": [flat(y)], "library": lib}, x)

    # (Peephole LSTMs from the builder crash Core ML's own runtime here, so none is written.)
    for name, peep, seq in [("coreml_lstm.mlmodel", False, True), ("coreml_lstm_last.mlmodel", False, False)]:
        b = NeuralNetworkBuilder([("x", datatypes.Array(I))], [("y", None)], disable_rank5_shape_mapping=False)
        b.add_unilstm("lstm", W_h=[W(H, H) for _ in range(4)], W_x=[W(H, I) for _ in range(4)], b=[W(H) for _ in range(4)], hidden_size=H, input_size=I,
                      input_names=["x"], output_names=["y", "h", "c"], output_all=seq, peep=[W(H) for _ in range(3)] if peep else None)
        run(name, b, "y")
    b = NeuralNetworkBuilder([("x", datatypes.Array(I))], [("y", None)], disable_rank5_shape_mapping=False)
    b.add_bidirlstm("bilstm", W_h=[W(H, H) for _ in range(4)], W_x=[W(H, I) for _ in range(4)], b=[W(H) for _ in range(4)],
                    W_h_back=[W(H, H) for _ in range(4)], W_x_back=[W(H, I) for _ in range(4)], b_back=[W(H) for _ in range(4)],
                    hidden_size=H, input_size=I, input_names=["x"], output_names=["y", "h", "c", "hb", "cb"], output_all=True)
    run("coreml_bilstm.mlmodel", b, "y")
    b = NeuralNetworkBuilder([("x", datatypes.Array(I))], [("y", None)], disable_rank5_shape_mapping=False)
    b.add_gru("gru", W_h=[W(H, H) for _ in range(3)], W_x=[W(H, I) for _ in range(3)], b=[W(H) for _ in range(3)], hidden_size=H, input_size=I,
              input_names=["x"], output_names=["y", "h"], output_all=True)
    run("coreml_gru.mlmodel", b, "y")

    # Sparse weights (iOS 17 constexpr_sparse_to_dense) in an ML Program.
    import coremltools.optimize.coreml as cto
    wp = r.normal(0, 0.3, (16, 12)).astype(np.float32)
    @mb.program(input_specs=[mb.TensorSpec(shape=(2, 12))], opset_version=ct.target.iOS17)
    def progs(x):
        return mb.linear(x=x, weight=wp, name="out")
    mp = ct.convert(progs, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS17)
    mp = cto.prune_weights(mp, cto.OptimizationConfig(global_config=cto.OpMagnitudePrunerConfig(target_sparsity=0.6, weight_threshold=1)))
    path = os.path.join(OUT, "coreml_sparse.mlpackage")
    shutil.rmtree(path, ignore_errors=True)
    mp.save(path)
    x = r.normal(0, 1, (2, 12)).astype(np.float32)
    y = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY).predict({list(mp.input_description)[0]: x})
    save("coreml_sparse.mlpackage", {"outputs": [flat(y["out"])], "library": lib + " (prune_weights 60%)"}, x)


if __name__ == "__main__":
    which = sys.argv[1:] or ["tf", "coreml", "openvino"]
    for w in which:
        print("==", w)
        {"tf": tf_models, "keras": keras_models, "coreml": coreml_models, "coreml_rnn": coreml_rnn_models, "openvino": openvino_models, "tensors": tensor_checks, "tensors_ov": tensor_checks_ov}[w]()
