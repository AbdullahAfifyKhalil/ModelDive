"""Fixtures and pandas / NumPy / SciPy / scikit-learn reference values for the data toolkit
(native/crates/core/src/datatk/tests.rs). Run with the repo .venv:

    .venv/bin/python research/test-models/make_datatk.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import KNNImputer
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, RobustScaler, StandardScaler

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "native", "crates", "core", "src", "datatk", "testdata")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(7)
n = 240
age = np.round(rng.normal(38, 11, n), 3)
age[rng.choice(n, 18, replace=False)] = np.nan
age[5] = 140.0  # an outlier
income = np.round(np.exp(rng.normal(10, 0.6, n)), 2)
score = np.round(rng.normal(0, 1, n) * 10 + age.clip(0, 100) * 0.3 + rng.normal(0, 1, n), 4)
score[np.isnan(score)] = np.round(rng.normal(10, 3, int(np.isnan(score).sum())), 4)
city = rng.choice(["Cairo", "Paris", "Lima", "Oslo", "Pune"], n, p=[0.35, 0.25, 0.2, 0.1, 0.1]).astype(object)
city[rng.choice(n, 12, replace=False)] = None
label = rng.choice(["A", "B", "C"], n, p=[0.6, 0.3, 0.1])
days = rng.integers(0, 900, n)
date = (pd.Timestamp("2022-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
group = rng.integers(0, 30, n)
texts = ["<p>Hello  <b>world</b></p>", "Call +1 (415) 555-2671 now", "mail jane@example.com", "Plain text", "Café  crème"]
text = [texts[i % len(texts)] + f" {i}" for i in range(n)]
df = pd.DataFrame({"id": np.arange(n), "age": age, "income": income, "score": score, "city": city, "label": label, "date": date, "group": group, "text": text})
df.to_csv(os.path.join(OUT, "fixture.csv"), index=False)
right = pd.DataFrame({"city": ["Cairo", "Paris", "Lima", "Oslo", "Rome"], "country": ["EG", "FR", "PE", "NO", "IT"], "pop": [21.3, 11.1, 10.7, 1.1, 4.3]})
right.to_csv(os.path.join(OUT, "right.csv"), index=False)

df = pd.read_csv(os.path.join(OUT, "fixture.csv"))
ref = {}
num = ["age", "income", "score"]
ref["describe"] = {c: {"mean": df[c].mean(), "std": df[c].std(), "q25": df[c].quantile(0.25), "median": df[c].median(), "q75": df[c].quantile(0.75), "skew": df[c].skew(), "kurt": df[c].kurt(), "missing": int(df[c].isna().sum())} for c in num}
for m in ["pearson", "spearman", "kendall"]:
    ref["corr_" + m] = df[num].corr(method=m).to_numpy().tolist()
lab = df["label"].astype(str)
cty = df["city"].fillna("").astype(str)
ref["cramers_v"] = float(stats.contingency.association(pd.crosstab(cty, lab).to_numpy(), method="cramer"))
ref["mutual_info"] = float(mutual_info_score(cty, lab))
ref["unique_city"] = int(df["city"].nunique())
ref["duplicates_city_label"] = int(df.duplicated(subset=["city", "label"]).sum())
ref["fill_mean_age"] = df["age"].fillna(df["age"].mean()).tolist()
ref["fill_median_age"] = df["age"].fillna(df["age"].median()).tolist()
ref["ffill_age"] = df["age"].ffill().tolist()
ref["interpolate_age"] = df["age"].interpolate().tolist()
ref["mode_city"] = df["city"].mode().iloc[0]
ref["knn_age"] = KNNImputer(n_neighbors=3).fit_transform(df[num])[:, 0].tolist()
q1, q3 = df["income"].quantile(0.25), df["income"].quantile(0.75)
ref["iqr_bounds_income"] = [q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)]
ref["iqr_removed_income"] = int(((df["income"] < ref["iqr_bounds_income"][0]) | (df["income"] > ref["iqr_bounds_income"][1])).sum())
ref["standard_income"] = StandardScaler().fit_transform(df[["income"]])[:, 0].tolist()
ref["minmax_income"] = MinMaxScaler().fit_transform(df[["income"]])[:, 0].tolist()
ref["robust_income"] = RobustScaler().fit_transform(df[["income"]])[:, 0].tolist()
ref["onehot_columns"] = list(pd.get_dummies(df, columns=["city"]).columns)
ref["ordinal_city"] = [None if np.isnan(x) else x for x in OrdinalEncoder(encoded_missing_value=np.nan).fit_transform(df[["city"]])[:, 0]]
ref["cut_income"] = [None if pd.isna(x) else int(x) for x in pd.cut(df["income"], bins=5, labels=False)]
ref["qcut_income"] = [None if pd.isna(x) else int(x) for x in pd.qcut(df["income"], q=4, labels=False)]
g = df.groupby("city", sort=True).agg(m=("income", "mean"), c=("age", "count"), s=("age", "size"), u=("label", "nunique"), sd=("score", "std"), md=("score", "median")).reset_index()
ref["group_city"] = {"city": g["city"].tolist(), "mean_income": g["m"].tolist(), "count_age": g["c"].tolist(), "size": g["s"].tolist(), "nunique_label": g["u"].tolist(), "std_score": g["sd"].tolist(), "median_score": g["md"].tolist()}
j = df.merge(right, on="city", how="left", sort=False)
ref["join_left"] = {"rows": len(j), "columns": list(j.columns), "pop": [None if pd.isna(x) else x for x in j["pop"]]}
ji = df.merge(right, on="city", how="inner", sort=False)
ref["join_inner"] = {"rows": len(ji), "ids": ji["id"].tolist()}
jo = df.merge(right, on="city", how="outer", sort=False)
ref["join_outer_rows"] = len(jo)
p = df.pivot_table(index="label", columns="city", values="income", aggfunc="mean").reset_index()
ref["pivot"] = {"columns": [str(c) for c in p.columns], "values": [[None if pd.isna(x) else x for x in r] for r in p.drop(columns=["label"]).to_numpy().tolist()]}
m = df.melt(id_vars=["id"], value_vars=["age", "income"])
ref["melt"] = {"rows": len(m), "value_sum": float(m["value"].sum())}
ref["rolling_mean_score"] = [None if pd.isna(x) else x for x in df["score"].rolling(3).mean()]
ref["rolling_group"] = [None if pd.isna(x) else x for x in df.groupby("label", sort=False)["score"].transform(lambda s: s.rolling(2).sum())]
ref["rank_score"] = df["score"].rank().tolist()
ref["pct_change_income"] = [None if pd.isna(x) else x for x in df["income"].pct_change(1, fill_method=None)]
ref["cumsum_age"] = [None if pd.isna(x) else x for x in df["age"].cumsum()]
f = df[((df["age"] >= 30) & (df["city"] == "Cairo")).fillna(False)]
ref["filter_count"] = len(f)
f2 = df[(~(df["city"].isna()) & (df["income"] * 2 > 50000)) | (df["label"] == "C")]
ref["filter2_count"] = len(f2)
s = df.sort_values(["label", "income"], ascending=[True, False], kind="stable")
ref["sort_ids"] = s["id"].tolist()
edges = np.histogram_bin_edges(df["income"], bins="auto")
ref["hist_bins_income"] = len(edges) - 1
ref["hist_counts_income"] = np.histogram(df["income"], bins=edges)[0].tolist()
(osm, osr), (slope, inter, r) = stats.probplot(df["score"])
ref["probplot"] = {"osm_first": osm[0], "osm_last": osm[-1], "osm_mid": osm[len(osm) // 2], "slope": slope, "intercept": inter, "r": r}
kde = stats.gaussian_kde(df["score"])
ref["kde_points"] = [-10.0, 0.0, 10.0, 25.0]
ref["kde"] = kde(ref["kde_points"]).tolist()
tr, te = train_test_split(df.index, train_size=0.8, stratify=df["label"], random_state=0)
ref["stratified_train_counts"] = df.loc[tr, "label"].value_counts().sort_index().to_dict()
ref["norm_ppf"] = [stats.norm.ppf(p) for p in [1e-10, 0.001, 0.025, 0.3, 0.5, 0.8, 0.999]]
ref["dt_year"] = pd.to_datetime(df["date"]).dt.year.tolist()[:20]
ref["dt_weekday"] = pd.to_datetime(df["date"]).dt.dayofweek.tolist()[:20]
with open(os.path.join(OUT, "reference.json"), "w") as fh:
    json.dump(ref, fh, indent=0, allow_nan=True)
print("wrote", OUT)
