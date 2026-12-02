//! Toolkit results against pandas 3.1 / NumPy 2.5 / SciPy 1.18 / scikit-learn 1.9 on a fixture
//! (`research/test-models/make_datatk.py` writes `testdata/`).

use super::frame::{Data, Frame};
use super::ops::{apply, Env};
use super::{chart, profile, stats as st, Recipe};
use crate::{obj, Json};

fn fixture() -> Frame {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/datatk/testdata/fixture.csv");
    super::frame::read(&dir, usize::MAX, &|_, _| true).unwrap()
}

fn reference() -> Json {
    Json::parse(include_str!("testdata/reference.json")).unwrap()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1.0 + b.abs())
}

fn vec_of(j: &Json) -> Vec<f64> {
    j.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
}

fn assert_vec(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(close(*a, *b, tol), "{what}[{i}]: {a} vs {b}");
    }
}

fn run(f: &Frame, step: Json) -> Frame {
    apply(&step, f.clone(), &mut Env { base: Some(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/datatk/testdata")), ..Default::default() }).unwrap().0
}

fn col(f: &Frame, c: &str) -> Vec<f64> {
    f.col(c).unwrap().data.to_f64()
}

#[test]
fn describe_matches_pandas() {
    let f = fixture();
    let r = reference();
    for c in ["age", "income", "score"] {
        let v = st::finite(&col(&f, c));
        let s = st::sorted(&v);
        let want = r.at(&["describe", c]).unwrap();
        let g = |k: &str| want.get(k).unwrap().as_f64().unwrap();
        assert!(close(st::mean(&v), g("mean"), 1e-12), "{c} mean");
        assert!(close(st::std(&v, 1), g("std"), 1e-12), "{c} std");
        assert!(close(st::quantile(&s, 0.25), g("q25"), 1e-12), "{c} q25");
        assert!(close(st::quantile(&s, 0.5), g("median"), 1e-12));
        assert!(close(st::quantile(&s, 0.75), g("q75"), 1e-12));
        assert!(close(st::skew(&v), g("skew"), 1e-10), "{c} skew {} vs {}", st::skew(&v), g("skew"));
        assert!(close(st::kurt(&v), g("kurt"), 1e-10), "{c} kurt");
        let p = profile::column(&f, f.index(c).unwrap());
        assert_eq!(p.get("missing").unwrap().as_i64().unwrap(), g("missing") as i64);
    }
    let p = profile::column(&f, f.index("city").unwrap());
    assert_eq!(p.get("unique").unwrap().as_i64().unwrap(), r.get("unique_city").unwrap().as_i64().unwrap());
}

#[test]
fn correlations_match_pandas_and_scipy() {
    let f = fixture().take(&(0..240).collect::<Vec<_>>());
    let r = reference();
    let sub = Frame::new(["age", "income", "score"].iter().map(|c| f.col(c).unwrap().clone()).collect());
    for m in ["pearson", "spearman", "kendall"] {
        let (_, got) = profile::matrix(&sub, m);
        let want = r.get(&format!("corr_{m}")).unwrap().as_array().unwrap();
        for (a, row) in got.iter().enumerate() {
            assert_vec(row, &vec_of(&want[a]), 1e-10, m);
        }
    }
    let city = profile::labels(&f.col("city").unwrap().data);
    let label = profile::labels(&f.col("label").unwrap().data);
    assert!(close(st::cramers_v(&city, &label), r.get("cramers_v").unwrap().as_f64().unwrap(), 1e-12));
    assert!(close(st::mutual_info(&city, &label), r.get("mutual_info").unwrap().as_f64().unwrap(), 1e-12));
    let ppf: Vec<f64> = [1e-10, 0.001, 0.025, 0.3, 0.5, 0.8, 0.999].iter().map(|&p| st::norm_ppf(p)).collect();
    assert_vec(&ppf, &vec_of(r.get("norm_ppf").unwrap()), 1e-12, "norm.ppf");
}

#[test]
fn cleaning_matches_pandas_and_sklearn() {
    let f = fixture();
    let r = reference();
    for (strat, key) in [("mean", "fill_mean_age"), ("median", "fill_median_age"), ("ffill", "ffill_age"), ("interpolate", "interpolate_age")] {
        let g = run(&f, obj! {"op" => "fill_missing", "columns" => vec!["age"], "strategy" => strat});
        assert_vec(&col(&g, "age"), &vec_of(r.get(key).unwrap()), 1e-12, key);
    }
    let g = run(&f, obj! {"op" => "fill_missing", "columns" => vec!["city"], "strategy" => "mode"});
    let want = r.get("mode_city").unwrap().as_str().unwrap();
    assert!(g.col("city").unwrap().data.to_text().iter().all(|x| x.is_some()));
    assert!(g.col("city").unwrap().data.to_text().iter().filter(|x| x.as_deref() == Some(want)).count() > f.col("city").unwrap().data.to_text().iter().filter(|x| x.as_deref() == Some(want)).count());
    let g = run(&f, obj! {"op" => "fill_missing", "columns" => vec!["age", "income", "score"], "strategy" => "knn", "k" => 3});
    assert_vec(&col(&g, "age"), &vec_of(r.get("knn_age").unwrap()), 1e-10, "KNNImputer");
    let g = run(&f, obj! {"op" => "outliers", "columns" => vec!["income"], "method" => "iqr", "action" => "remove"});
    assert_eq!(f.rows() - g.rows(), r.get("iqr_removed_income").unwrap().as_i64().unwrap() as usize);
    let g = run(&f, obj! {"op" => "dedup", "columns" => vec!["city", "label"]});
    assert_eq!(f.rows() - g.rows(), r.get("duplicates_city_label").unwrap().as_i64().unwrap() as usize);
    let g = run(&f, obj! {"op" => "normalize_text", "columns" => vec!["text"], "ops" => vec!["strip_html", "collapse_spaces", "strip_accents", "lower"]});
    assert_eq!(g.col("text").unwrap().data.cell(0).text(), "hello world 0");
    assert_eq!(g.col("text").unwrap().data.cell(4).text(), "cafe creme 4");
    let g = run(&f, obj! {"op" => "pii", "columns" => vec!["text"], "action" => "redact"});
    assert_eq!(g.col("text").unwrap().data.cell(1).text(), "Call [PHONE] now 1");
    assert_eq!(g.col("text").unwrap().data.cell(2).text(), "mail [EMAIL] 2");
}

#[test]
fn features_match_sklearn_and_pandas() {
    let f = fixture();
    let r = reference();
    for (m, key) in [("standard", "standard_income"), ("minmax", "minmax_income"), ("robust", "robust_income")] {
        let g = run(&f, obj! {"op" => "scale", "columns" => vec!["income"], "method" => m});
        assert_vec(&col(&g, "income"), &vec_of(r.get(key).unwrap()), 1e-10, key);
    }
    let g = run(&f, obj! {"op" => "encode", "columns" => vec!["city"], "method" => "onehot"});
    let want: Vec<String> = r.get("onehot_columns").unwrap().as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    assert_eq!(g.names(), want);
    let g = run(&f, obj! {"op" => "encode", "columns" => vec!["city"], "method" => "ordinal"});
    assert_vec(&col(&g, "city"), &vec_of(r.get("ordinal_city").unwrap()), 0.0, "OrdinalEncoder");
    let g = run(&f, obj! {"op" => "bin", "columns" => vec!["income"], "method" => "width", "bins" => 5});
    assert_vec(&col(&g, "income_bin"), &vec_of(r.get("cut_income").unwrap()), 0.0, "pd.cut");
    let g = run(&f, obj! {"op" => "bin", "columns" => vec!["income"], "method" => "quantile", "bins" => 4});
    assert_vec(&col(&g, "income_bin"), &vec_of(r.get("qcut_income").unwrap()), 0.0, "pd.qcut");
    let g = run(&f, obj! {"op" => "datetime_parts", "columns" => vec!["date"], "parts" => vec!["year", "weekday"]});
    assert_vec(&col(&g, "date_year")[..20], &vec_of(r.get("dt_year").unwrap()), 0.0, "dt.year");
    assert_vec(&col(&g, "date_weekday")[..20], &vec_of(r.get("dt_weekday").unwrap()), 0.0, "dt.dayofweek");
}

#[test]
fn transforms_match_pandas() {
    let f = fixture();
    let r = reference();
    let g = run(&f, obj! {"op" => "group", "by" => vec!["city"], "aggs" => Json::Array(vec![
        obj! {"column" => "income", "fn" => "mean", "as" => "m"}, obj! {"column" => "age", "fn" => "count", "as" => "c"},
        obj! {"column" => "age", "fn" => "size", "as" => "s"}, obj! {"column" => "label", "fn" => "nunique", "as" => "u"},
        obj! {"column" => "score", "fn" => "std", "as" => "sd"}, obj! {"column" => "score", "fn" => "median", "as" => "md"}])});
    let w = r.get("group_city").unwrap();
    let cities: Vec<String> = g.col("city").unwrap().data.to_text().into_iter().map(|x| x.unwrap()).collect();
    assert_eq!(cities, w.get("city").unwrap().as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>());
    for (ours, theirs) in [("m", "mean_income"), ("c", "count_age"), ("s", "size"), ("u", "nunique_label"), ("sd", "std_score"), ("md", "median_score")] {
        assert_vec(&col(&g, ours), &vec_of(w.get(theirs).unwrap()), 1e-12, theirs);
    }
    let g = run(&f, obj! {"op" => "join", "path" => "right.csv", "on" => vec!["city"], "how" => "left"});
    let w = r.get("join_left").unwrap();
    assert_eq!(g.rows() as i64, w.get("rows").unwrap().as_i64().unwrap());
    assert_eq!(g.names(), w.get("columns").unwrap().as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>());
    assert_vec(&col(&g, "pop"), &vec_of(w.get("pop").unwrap()), 0.0, "merge left");
    let g = run(&f, obj! {"op" => "join", "path" => "right.csv", "on" => vec!["city"], "how" => "inner"});
    assert_vec(&col(&g, "id"), &vec_of(r.at(&["join_inner", "ids"]).unwrap()), 0.0, "merge inner");
    let g = run(&f, obj! {"op" => "join", "path" => "right.csv", "on" => vec!["city"], "how" => "outer"});
    assert_eq!(g.rows() as i64, r.get("join_outer_rows").unwrap().as_i64().unwrap());
    let g = run(&f, obj! {"op" => "pivot", "index" => "label", "columns" => "city", "values" => "income", "fn" => "mean"});
    let w = r.get("pivot").unwrap();
    assert_eq!(g.names(), w.get("columns").unwrap().as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>());
    for (i, row) in w.get("values").unwrap().as_array().unwrap().iter().enumerate() {
        let got: Vec<f64> = g.cols[1..].iter().map(|c| c.data.to_f64()[i]).collect();
        assert_vec(&got, &vec_of(row), 1e-12, "pivot_table");
    }
    let g = run(&f, obj! {"op" => "melt", "id_vars" => vec!["id"], "value_vars" => vec!["age", "income"]});
    assert_eq!(g.rows() as i64, r.at(&["melt", "rows"]).unwrap().as_i64().unwrap());
    assert!(close(st::finite(&col(&g, "value")).iter().sum(), r.at(&["melt", "value_sum"]).unwrap().as_f64().unwrap(), 1e-12));
    for (step, key, c) in [
        (obj! {"op" => "window", "column" => "score", "fn" => "rolling_mean", "window" => 3}, "rolling_mean_score", "score_rolling_mean"),
        (obj! {"op" => "window", "column" => "score", "fn" => "rolling_sum", "window" => 2, "by" => vec!["label"], "as" => "rg"}, "rolling_group", "rg"),
        (obj! {"op" => "window", "column" => "score", "fn" => "rank"}, "rank_score", "score_rank"),
        (obj! {"op" => "window", "column" => "income", "fn" => "pct_change", "window" => 1}, "pct_change_income", "income_pct_change"),
        (obj! {"op" => "window", "column" => "age", "fn" => "cumsum"}, "cumsum_age", "age_cumsum"),
    ] {
        let g = run(&f, step);
        assert_vec(&col(&g, c), &vec_of(r.get(key).unwrap()), 1e-10, key);
    }
    let g = run(&f, obj! {"op" => "filter", "expr" => "age >= 30 and city == \"Cairo\""});
    assert_eq!(g.rows() as i64, r.get("filter_count").unwrap().as_i64().unwrap());
    let g = run(&f, obj! {"op" => "filter", "expr" => "(not isnull(city) and income * 2 > 50000) or label == 'C'"});
    assert_eq!(g.rows() as i64, r.get("filter2_count").unwrap().as_i64().unwrap());
    let g = run(&f, obj! {"op" => "sort", "by" => vec!["label", "income"], "descending" => Json::Array(vec![Json::Bool(false), Json::Bool(true)])});
    assert_vec(&col(&g, "id"), &vec_of(r.get("sort_ids").unwrap()), 0.0, "sort_values");
}

#[test]
fn charts_match_numpy_and_scipy() {
    let f = fixture();
    let r = reference();
    let h = chart::chart(&f, &obj! {"kind" => "histogram", "x" => "income"}).unwrap();
    assert_eq!(h.get("bins").unwrap().as_i64().unwrap(), r.get("hist_bins_income").unwrap().as_i64().unwrap());
    assert_vec(&vec_of(h.at(&["series"]).unwrap().as_array().unwrap()[0].get("counts").unwrap()), &vec_of(r.get("hist_counts_income").unwrap()), 0.0, "np.histogram");
    let s = st::sorted(&col(&f, "score"));
    let q = st::probplot_quantiles(s.len());
    let p = r.get("probplot").unwrap();
    let g = |k: &str| p.get(k).unwrap().as_f64().unwrap();
    assert!(close(q[0], g("osm_first"), 1e-12) && close(q[q.len() - 1], g("osm_last"), 1e-12) && close(q[q.len() / 2], g("osm_mid"), 1e-12));
    let (a, b) = st::linfit(&q, &s);
    assert!(close(b, g("slope"), 1e-10) && close(a, g("intercept"), 1e-10));
    assert!(close(st::pearson(&q, &s), g("r"), 1e-12));
    let kde = st::kde(&col(&f, "score"), &vec_of(r.get("kde_points").unwrap()));
    assert_vec(&kde, &vec_of(r.get("kde").unwrap()), 1e-10, "gaussian_kde");
    for k in chart::KINDS {
        let spec = match *k {
            "timeseries" => obj! {"kind" => *k, "x" => "date", "y" => "income"},
            "box" | "violin" => obj! {"kind" => *k, "y" => "income", "by" => "label"},
            _ => obj! {"kind" => *k},
        };
        chart::chart(&f, &spec).unwrap_or_else(|e| panic!("{k}: {e}"));
    }
}

#[test]
fn splits_sampling_balance() {
    let f = fixture();
    let r = reference();
    let g = run(&f, obj! {"op" => "split", "method" => "stratified", "by" => "label", "ratios" => vec![0.8, 0.2]});
    let want = r.get("stratified_train_counts").unwrap();
    for k in ["A", "B", "C"] {
        let n = (0..g.rows()).filter(|&i| g.col("label").unwrap().data.cell(i).text() == k && g.col("split").unwrap().data.cell(i).text() == "train").count();
        assert_eq!(n as i64, want.get(k).unwrap().as_i64().unwrap(), "stratified train count for {k}");
    }
    let g = run(&f, obj! {"op" => "split", "method" => "group", "by" => "group"});
    let mut part: std::collections::HashMap<String, String> = Default::default();
    for i in 0..g.rows() {
        let k = g.col("group").unwrap().data.cell(i).text();
        let p = g.col("split").unwrap().data.cell(i).text();
        assert_eq!(part.entry(k).or_insert(p.clone()), &p, "a group in two parts");
    }
    let g = run(&f, obj! {"op" => "split", "method" => "time", "by" => "date", "ratios" => vec![0.5, 0.5]});
    let t = |p: &str| -> Vec<String> { (0..g.rows()).filter(|&i| g.col("split").unwrap().data.cell(i).text() == p).map(|i| g.col("date").unwrap().data.cell(i).text()).collect() };
    assert!(t("train").iter().max() <= t("validation").iter().min());
    let g = run(&f, obj! {"op" => "sample", "n" => 50, "method" => "stratified", "by" => "label"});
    assert_eq!(g.rows(), 50);
    let g = run(&f, obj! {"op" => "balance", "label" => "label", "method" => "undersample"});
    let counts = |g: &Frame| { let mut m: std::collections::HashMap<String, usize> = Default::default(); for s in profile::labels(&g.col("label").unwrap().data) { *m.entry(s).or_default() += 1; } m };
    let c = counts(&g);
    assert!(c.values().all(|&v| v == *c.values().min().unwrap()));
    let g = run(&f, obj! {"op" => "balance", "label" => "label", "method" => "smote"});
    let c = counts(&g);
    assert!(c.values().all(|&v| v == *c.values().max().unwrap()));
}

#[test]
fn label_noise_finds_flipped_labels() {
    // Two clear clusters; three labels flipped.
    let mut rows = Vec::new();
    for i in 0..60 {
        let a = i < 30;
        let x = if a { 0.0 } else { 10.0 } + (i % 7) as f64 * 0.1;
        let flipped = [3, 17, 44].contains(&i);
        rows.push(obj! {"x" => x, "y" => (i % 5) as f64 * 0.1, "label" => if a != flipped { "a" } else { "b" }});
    }
    let f = Frame::from_rows(&rows);
    let g = run(&f, obj! {"op" => "label_noise", "label" => "label", "k" => 5});
    let flagged: Vec<usize> = (0..g.rows()).filter(|&i| g.col("label_issue").unwrap().data.cell(i).text() == "True").collect();
    assert_eq!(flagged, vec![3, 17, 44]);
}

#[test]
fn recipe_undo_redo_json_python() {
    let f = fixture();
    let mut h = super::History::new(f.clone(), "fixture.csv");
    h.push(obj! {"op" => "filter", "expr" => "income > 10000"}).unwrap();
    h.push(obj! {"op" => "fill_missing", "columns" => vec!["age"], "strategy" => "median"}).unwrap();
    let after = h.current().clone();
    assert!(h.undo());
    assert_eq!(h.cursor, 1);
    assert!(h.redo().unwrap());
    assert_eq!(*h.current(), after);
    let j = h.recipe.to_json();
    let r = Recipe::from_json(&Json::parse(&j.to_compact()).unwrap()).unwrap();
    assert_eq!(r.apply(f, None).unwrap().0, after);
    let py = r.python();
    assert!(py.contains("df = df[((df[\"income\"] > 10000)).fillna(False).astype(bool)]"), "{py}");
    assert!(py.contains("fillna(df[c].median())"));
    assert!(Recipe::from_json(&obj! {"steps" => vec![obj! {"op" => "nope"}]}).is_err());
}

#[test]
fn streaming_equals_in_memory() {
    let f = fixture();
    let dir = std::env::temp_dir().join(format!("datatk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.csv");
    f.save(&input).unwrap();
    let r = Recipe { source: input.display().to_string(), steps: vec![
        obj! {"op" => "filter", "expr" => "income > 5000"},
        obj! {"op" => "fill_missing", "columns" => vec!["age"], "strategy" => "mean"},
        obj! {"op" => "scale", "columns" => vec!["income"], "method" => "standard"},
        obj! {"op" => "encode", "columns" => vec!["city"], "method" => "onehot"},
        obj! {"op" => "dedup", "columns" => vec!["label", "group"]},
        obj! {"op" => "split", "method" => "random"},
    ] };
    let out = dir.join("out.csv");
    let rep = super::stream::run(&r, &input, &out, 37, &|_, _| true).unwrap();
    assert_eq!(rep.get("passes").unwrap().as_i64().unwrap(), 4);
    let streamed = super::frame::read(&out, usize::MAX, &|_, _| true).unwrap();
    let memory = r.apply(f, None).unwrap().0;
    assert_eq!(streamed.rows(), memory.rows());
    assert_eq!(streamed.names(), memory.names());
    for (a, b) in streamed.cols.iter().zip(&memory.cols) {
        match (&a.data, &b.data) {
            (Data::Num(x), Data::Num(y)) => assert_vec(x, y, 1e-9, &a.name),
            _ => assert_eq!(a.data.to_text(), b.data.to_text(), "{}", a.name),
        }
    }
    let p = super::stream::profile(&input, 50, &|_, _| true, &mut |_| {}).unwrap();
    assert_eq!(p.get("rows").unwrap().as_i64().unwrap(), 240);
    let _ = std::fs::remove_dir_all(&dir);
}
