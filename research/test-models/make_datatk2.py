"""Fixtures and reference values for the data toolkit, round two (native/crates/core/src/datatk/
tests2.rs): Pillow resize / convert, SciPy Laplacian, imagehash's algorithms (re-implemented
with Pillow + scipy.fftpack, the package is not installed), scipy.signal.resample_poly, librosa's
trim / mel / MFCC definitions (re-implemented with NumPy + scipy.fft — librosa is not installed),
SciPy KS / chi-square / kstwobign, scikit-learn LocalOutlierFactor / IsolationForest /
IterativeImputer. Run with the repo .venv:

    .venv/bin/python research/test-models/make_datatk2.py
"""
import io
import json
import os
import wave

import numpy as np
import scipy
import scipy.fftpack
import scipy.fft
from PIL import Image
from scipy import ndimage, signal, stats
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.neighbors import LocalOutlierFactor

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "native", "crates", "core", "src", "datatk", "testdata")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(11)
ref = {}

# ---------------------------------------------------------------- images
w, h = 40, 30
yy, xx = np.mgrid[0:h, 0:w]
img = np.stack([(xx * 6) % 256, (yy * 8) % 256, ((xx + yy) * 4 + 30) % 256], -1).astype(np.int32)
img = np.clip(img + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
img[10:18, 12:22] = [250, 40, 40]
pim = Image.fromarray(img, "RGB")
with open(os.path.join(OUT, "img.ppm"), "wb") as f:
    f.write(b"P6\n%d %d\n255\n" % (w, h) + img.tobytes())
pim.save(os.path.join(OUT, "img.png"))  # zlib-compressed, filtered: checks our decoder
rgba = np.concatenate([img, (np.arange(w * h).reshape(h, w, 1) % 256).astype(np.uint8)], -1)
Image.fromarray(rgba, "RGBA").save(os.path.join(OUT, "img_rgba.png"))
blur = pim.resize((10, 8), Image.BILINEAR).resize((w, h), Image.BILINEAR)
with open(os.path.join(OUT, "img_blur.ppm"), "wb") as f:
    f.write(b"P6\n%d %d\n255\n" % (w, h) + np.asarray(blur).tobytes())

filters = {"nearest": Image.NEAREST, "box": Image.BOX, "bilinear": Image.BILINEAR, "hamming": Image.HAMMING, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}
ref["resize"] = {}
for name, flt in filters.items():
    for size in [(17, 13), (64, 48), (40, 11)]:
        ref["resize"][f"{name}_{size[0]}x{size[1]}"] = np.asarray(pim.resize(size, flt)).reshape(-1).tolist()
ref["gray"] = np.asarray(pim.convert("L")).reshape(-1).tolist()
ref["hsv"] = np.asarray(pim.convert("HSV")).reshape(-1).tolist()
ref["ycbcr_pil"] = np.asarray(pim.convert("YCbCr")).reshape(-1).tolist()
g = np.asarray(pim.convert("L")).astype(float)
ref["sharpness"] = float(ndimage.laplace(g).var())
ref["sharpness_blur"] = float(ndimage.laplace(np.asarray(blur.convert("L")).astype(float)).var())


def bits(a):
    return int("".join("1" if v else "0" for v in a.reshape(-1)), 2)


def phash(im):
    p = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS)).astype(float)
    d = scipy.fftpack.dct(scipy.fftpack.dct(p, axis=0), axis=1)[:8, :8]
    return bits(d > np.median(d))


def ahash(im):
    p = np.asarray(im.convert("L").resize((8, 8), Image.LANCZOS)).astype(float)
    return bits(p > p.mean())


def dhash(im):
    p = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS)).astype(float)
    return bits(p[:, 1:] > p[:, :-1])


ref["phash"] = "%016x" % phash(pim)
ref["ahash"] = "%016x" % ahash(pim)
ref["dhash"] = "%016x" % dhash(pim)
ref["phash_blur"] = "%016x" % phash(blur)
ref["rgba_rgb_first"] = np.asarray(Image.fromarray(rgba, "RGBA").convert("RGB")).reshape(-1)[:30].tolist()

# ---------------------------------------------------------------- audio
sr = 22050
t = np.arange(int(sr * 1.3)) / sr
y = 0.5 * np.sin(2 * np.pi * 440 * t) * (t > 0.3) * (t < 1.0) + 0.002 * rng.standard_normal(t.size)
pcm = np.clip(np.round(y * 32767), -32768, 32767).astype("<i2")
with wave.open(os.path.join(OUT, "tone.wav"), "wb") as wv:
    wv.setnchannels(1)
    wv.setsampwidth(2)
    wv.setframerate(sr)
    wv.writeframes(pcm.tobytes())
y = (pcm.astype(np.float32) / 32768.0)
rs = signal.resample_poly(y.astype(np.float64), 16000, 22050)
ref["resample_len"] = int(rs.size)
ref["resample_head"] = rs[:2000:7].tolist()
ref["resample_mid"] = rs[8000:8200].tolist()
ref["resample_3_2"] = signal.resample_poly(y[:3000].astype(np.float64), 3, 2)[:600].tolist()


def frame_rms(y, frame=2048, hop=512):
    yp = np.pad(y.astype(np.float64), frame // 2, mode="constant")
    n = 1 + (yp.size - frame) // hop
    return np.array([np.sqrt(np.mean(yp[i * hop:i * hop + frame] ** 2)) for i in range(n)])


def trim(y, top_db=60, frame=2048, hop=512):
    r = frame_rms(y, frame, hop)
    db = 10 * np.log10(np.maximum(1e-10, r ** 2)) - 10 * np.log10(np.maximum(1e-10, r.max() ** 2))
    nz = np.flatnonzero(db > -top_db)
    return int(nz[0] * hop), int(min(y.size, (nz[-1] + 1) * hop))


ref["trim_60"] = trim(y, 60)
ref["trim_30"] = trim(y, 30)


def hz_to_mel(f):
    f = np.asanyarray(f, dtype=float)
    m = f / (200.0 / 3)
    lg = f >= 1000
    m = np.where(lg, 15 + np.log(np.maximum(f, 1e-12) / 1000) / (np.log(6.4) / 27), m)
    return m


def mel_to_hz(m):
    m = np.asanyarray(m, dtype=float)
    f = m * 200.0 / 3
    return np.where(m >= 15, 1000 * np.exp(np.log(6.4) / 27 * (m - 15)), f)


def mel_filters(sr, n_fft, n_mels):
    fftf = np.fft.rfftfreq(n_fft, 1.0 / sr)
    melf = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2))
    fd = np.diff(melf)
    ramps = np.subtract.outer(melf, fftf)
    wts = np.zeros((n_mels, fftf.size))
    for i in range(n_mels):
        wts[i] = np.maximum(0, np.minimum(-ramps[i] / fd[i], ramps[i + 2] / fd[i + 1]))
    wts *= (2.0 / (melf[2:n_mels + 2] - melf[:n_mels]))[:, None]
    return wts


def power_stft(y, n_fft=2048, hop=512):
    yp = np.pad(y.astype(np.float64), n_fft // 2, mode="constant")
    win = signal.get_window("hann", n_fft, fftbins=True)
    n = 1 + (yp.size - n_fft) // hop
    fr = np.stack([yp[i * hop:i * hop + n_fft] * win for i in range(n)])
    return np.abs(np.fft.rfft(fr, axis=1)) ** 2


fb = mel_filters(sr, 2048, 128)
ref["mel_fb_row10"] = fb[10].tolist()
ref["mel_fb_sum"] = float(fb.sum())
S = power_stft(y) @ fb.T
ref["mel_frames"] = int(S.shape[0])
ref["mel_frame20"] = S[20].tolist()
db = 10 * np.log10(np.maximum(1e-10, S))
db = np.maximum(db, db.max() - 80)
mf = scipy.fft.dct(db, axis=1, type=2, norm="ortho")[:, :20]
ref["mfcc_frame20"] = mf[20].tolist()
ref["mfcc_frame3"] = mf[3].tolist()

# ---------------------------------------------------------------- checks
a = rng.normal(0, 1, 400)
b = rng.normal(0.3, 1.2, 300)
d, _ = stats.ks_2samp(a, b)
en = 400 * 300 / 700
ref["ks"] = {"a": a.tolist(), "b": b.tolist(), "d": float(d), "p_asymp": float(stats.kstwobign.sf(d * np.sqrt(en)))}
edges = np.quantile(a, np.arange(1, 10) / 10)
ea = np.bincount(np.searchsorted(edges, a, side="left"), minlength=10) / a.size
eb = np.bincount(np.searchsorted(edges, b, side="left"), minlength=10) / b.size
ea, eb = np.maximum(ea, 1e-4), np.maximum(eb, 1e-4)
ref["psi"] = float(np.sum((eb - ea) * np.log(eb / ea)))
tab = np.array([[30, 14, 6], [20, 22, 9]])
chi, p, dof, _ = stats.chi2_contingency(tab)
ref["chi2"] = {"table": tab.tolist(), "chi2": float(chi), "p": float(p), "dof": int(dof)}
chi, p, dof, _ = stats.chi2_contingency(np.array([[12, 30], [25, 18]]))
ref["chi2_yates"] = {"chi2": float(chi), "p": float(p)}
ref["chi2_sf"] = [float(stats.chi2.sf(x, k)) for x, k in [(3.2, 1), (7.5, 4), (40.0, 30), (0.5, 2)]]
ref["kstwobign"] = [float(stats.kstwobign.sf(x)) for x in [0.3, 0.8, 1.0, 1.2, 1.7, 2.5]]

X = rng.normal(0, 1, (300, 3))
X[:5] += 6
X[5:8] *= 4
lof = LocalOutlierFactor(n_neighbors=20).fit(X)
iso = IsolationForest(random_state=0).fit(X)
ref["anomaly"] = {"x": X.tolist(), "lof": (-lof.negative_outlier_factor_).tolist(), "iforest": (-iso.score_samples(X)).tolist()}

M = rng.normal(0, 1, (120, 4))
M[:, 1] = 2 * M[:, 0] + 0.3 * rng.normal(0, 1, 120)
M[:, 3] = M[:, 1] - M[:, 2] + 0.2 * rng.normal(0, 1, 120)
Mm = M.copy()
miss = rng.random(M.shape) < 0.15
miss[:, 2] = rng.random(120) < 0.05
Mm[miss] = np.nan
ii = IterativeImputer(random_state=0)
ref["iterative"] = {"x": [[None if np.isnan(v) else float(v) for v in r] for r in Mm], "filled": ii.fit_transform(Mm).tolist(), "n_iter": int(ii.n_iter_)}

with open(os.path.join(OUT, "reference2.json"), "w") as f:
    json.dump(ref, f)
print("wrote", OUT, "PIL", Image.__version__ if hasattr(Image, "__version__") else "", "scipy", scipy.__version__)
