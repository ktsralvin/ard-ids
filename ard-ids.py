#!/usr/bin/env python3
#
#python3 ard-ids.py <dataset.csv>
#

import os
import sys
import time
import csv
from collections import Counter
from typing import Optional, Tuple, List, Dict

BANNER = r"""
 █████╗ ██████╗ ██████╗       ██╗██████╗ ███████╗
██╔══██╗██╔══██╗██╔══██╗      ██║██╔══██╗██╔════╝
███████║██████╔╝██║  ██║█████╗██║██║  ██║███████╗
██╔══██║██╔══██╗██║  ██║╚════╝██║██║  ██║╚════██║
██║  ██║██║  ██║██████╔╝      ██║██████╔╝███████║
╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝       ╚═╝╚═════╝ ╚══════╝
""".strip("\n")

# time duration
def fmt_dur(sec: float) -> str:
    s = int(round(sec))
    m, s = divmod(s, 60)
    if m > 0:
        return f"{m} minute, {s} second"
    return f"{s} second"


def bar(pct: int, width: int = 22) -> str:
    pct = max(0, min(100, int(pct)))
    filled = int(width * pct / 100)
    return "█" * filled + "-" * (width - filled)


def print_step(title: str, dt: float) -> None:
    print(f"{title:<16} ------------> {bar(100)} 100% duration: {fmt_dur(dt)}")


def run_step(title: str, fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    dt = time.perf_counter() - t0
    print_step(title, dt)
    return out, dt

# force TF init 
def warmup_tensorflow_full() -> None:

    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Input, GRU, Dense

        try:
            tf.get_logger().setLevel("ERROR")
            tf.autograph.set_verbosity(0)
        except Exception:
            pass

        model = Sequential([
            Input(shape=(1, 1)),
            GRU(1),
            Dense(1, activation="sigmoid"),
        ])
        # forward pass triggers backend init (CUDA/cuDNN factories etc.)
        x = np.zeros((1, 1, 1), dtype=np.float32)
        _ = model(x, training=False)
    except Exception:
        
        pass

# csv handling
def detect_sep(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        sample = f.read(8192)
    try:
        d = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        return d.delimiter
    except Exception:
        return ";" if sample.count(";") > sample.count(",") else ","


def normalize_cols(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return df


def guess_label_col(df, override: Optional[str]) -> str:
    if override:
        c = override.strip().lower()
        if c not in df.columns:
            raise ValueError(f"Label column '{c}' not found.")
        return c
    for c in ("label", "attack_cat", "class", "target", "y"):
        if c in df.columns:
            return c
    return df.columns[-1]


def load_dataset(path: str, sep: str) -> Tuple[object, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    used_sep = detect_sep(path) if sep == "auto" else sep
    import pandas as pd
    df = pd.read_csv(path, sep=used_sep, low_memory=False)
    if df.shape[1] <= 1:
        raise ValueError("Delimiter mismatch (parsed 1 column). Try --sep ';' or --sep ','.")
    return normalize_cols(df), used_sep


def parse_features(df, label_col: str):
    import numpy as np
    import pandas as pd

    y = df[label_col].astype(str).str.strip().str.lower()
    feat_cols = [c for c in df.columns if c not in (label_col, "label_num")]
    X = df[feat_cols].copy()

    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(X[c]):
            continue
        s = X[c].astype(str)
        s = s.str.replace(".", "", regex=False)   # thousand dot
        s = s.str.replace(",", ".", regex=False)  # decimal comma
        X[c] = pd.to_numeric(s, errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    return X, y, feat_cols

# mi ranking + adaptive top-n
def mi_rank(X, y, seed: int, mi_sample: int):
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import mutual_info_classif

    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    Xn = X[numeric_cols]
    yv = y

    if mi_sample and len(Xn) > mi_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Xn), size=mi_sample, replace=False)
        Xn = Xn.iloc[idx]
        yv = yv.iloc[idx]

    Xv = SimpleImputer(strategy="median").fit_transform(Xn.values)
    Xv = np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0)

    y_num = LabelEncoder().fit_transform(yv.values)
    mi = mutual_info_classif(Xv, y_num, random_state=seed)

    return pd.Series(mi, index=numeric_cols).sort_values(ascending=False)


def adaptive_topn(mi_sorted, coverage: float, cap: int, fixed: Optional[int]) -> int:
    if fixed is not None:
        return max(1, min(int(fixed), len(mi_sorted)))

    total = float(mi_sorted.sum())
    if total <= 0:
        return max(1, min(cap, len(mi_sorted)))

    import numpy as np
    cum = (mi_sorted.cumsum() / total).values
    n = int(np.searchsorted(cum, coverage) + 1)
    return max(1, min(n, cap, len(mi_sorted)))

# class breakdown
def choose_anomaly(classes: List[str], counts: Dict[str, int], forced: Optional[int]) -> int:
    print("\nClass:")
    for i, c in enumerate(classes):
        print(f"{i} {c}\t{counts.get(c, 0)}")

    default_idx = 0
    for i, c in enumerate(classes):
        if c not in ("benign", "normal"):
            default_idx = i
            break
    if len(classes) > 1 and default_idx == 0:
        default_idx = 1

    if forced is not None:
        idx = forced if 0 <= forced < len(classes) else default_idx
        print(f"\nSelect anomaly code (default {default_idx}): {idx}")
        print(f"\nAnomaly selected: {idx}")
        return idx

    raw = input(f"\nSelect anomaly code (default {default_idx}): ").strip()
    if raw == "":
        idx = default_idx
    else:
        try:
            idx = int(raw)
        except Exception:
            idx = default_idx

    if idx < 0 or idx >= len(classes):
        idx = default_idx

    print(f"\nAnomaly selected: {idx}")
    return idx

# balancing dataset: gmm + adasyn
def balance_dataset(X_train, y_train, attack_idx: int,
                    gmm_components: int, gmm_mult: float,
                    adasyn_ratio: float, use_adasyn: bool):
    import numpy as np
    from sklearn.mixture import GaussianMixture
    from collections import Counter

    X_a = X_train[y_train == attack_idx]

    if X_a.shape[0] >= 50 and gmm_mult > 0:
        gmm = GaussianMixture(n_components=gmm_components, covariance_type="full", random_state=42)
        gmm.fit(X_a)
        n_syn = int(X_a.shape[0] * gmm_mult)
        if n_syn > 0:
            X_syn, _ = gmm.sample(n_syn)
            y_syn = np.full((n_syn,), attack_idx, dtype="int32")
            X_train = np.vstack([X_train, X_syn.astype("float32")])
            y_train = np.concatenate([y_train, y_syn])

    if (not use_adasyn) or adasyn_ratio <= 0:
        return X_train.astype("float32"), y_train.astype("int32")

    try:
        from imblearn.over_sampling import ADASYN
    except Exception:
        return X_train.astype("float32"), y_train.astype("int32")

    cnt = Counter(y_train)
    min_count = cnt.get(attack_idx, 0)
    if min_count <= 0:
        return X_train.astype("float32"), y_train.astype("int32")

    target = int(min_count * adasyn_ratio)
    ada = ADASYN(sampling_strategy={attack_idx: target}, n_neighbors=5, random_state=42)
    Xr, yr = ada.fit_resample(X_train, y_train)
    return Xr.astype("float32"), yr.astype("int32")

# learning dataset:gru + fuzzy
def make_seq(X2d, y1d, T: int):
    import numpy as np
    Xs, ys = [], []
    for i in range(len(X2d) - T + 1):
        Xs.append(X2d[i:i + T])
        ys.append(y1d[i + T - 1])
    return np.array(Xs, dtype="float32"), np.array(ys, dtype="int32")


def train_and_eval(X_train, y_train, X_test, y_test, attack_idx: int,
                   timesteps: int, epochs: int, batch: int, lr: float, patience: int,
                   final_mode: str,
                   low: float, high: float, sigma: float,
                   ta: float, tb: float, tc: float, td: float):
    import numpy as np
    from sklearn.metrics import confusion_matrix, precision_recall_curve
    from scipy.stats import norm

    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, GRU, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping

    try:
        tf.get_logger().setLevel("ERROR")
        tf.autograph.set_verbosity(0)
    except Exception:
        pass

    X_tr, y_tr = make_seq(X_train, y_train, timesteps)
    X_te, y_te = make_seq(X_test, y_test, timesteps)

    n_cls = int(len(np.unique(y_train)))
    T, F = X_tr.shape[1], X_tr.shape[2]

    model = Sequential([
        Input(shape=(T, F)),
        GRU(32),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(n_cls, activation="softmax"),
    ])
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)

    model.fit(X_tr, y_tr, validation_split=0.2, epochs=epochs,
              batch_size=batch, callbacks=[es], verbose=0)

    prob = model.predict(X_te, verbose=0)
    score = prob[:, attack_idx]
    y_true = (y_te == attack_idx).astype(int)

    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = (2 * prec * rec) / (prec + rec + 1e-12)
    k = int(np.nanargmax(f1))
    best_thr = float(thr[k] if k < len(thr) else thr[-1])

    base = (score >= best_thr).astype(int)
    border = (score >= low) & (score <= high)

    g = norm.pdf(score, loc=best_thr, scale=sigma)
    g = (g - g.min()) / (g.max() - g.min() + 1e-12)
    pred_gauss = base.copy()
    pred_gauss[border] = (g[border] >= 0.5).astype(int)

    def trap(x, a, b, c, d):
        return np.clip(
            np.minimum((x - a) / (b - a + 1e-12), np.minimum(1.0, (d - x) / (d - c + 1e-12))),
            0.0, 1.0
        )

    tr = trap(score, ta, tb, tc, td)
    pred_trap = base.copy()
    pred_trap[border] = (tr[border] >= 0.5).astype(int)

    if final_mode == "gru":
        y_pred = base
    elif final_mode == "gauss":
        y_pred = pred_gauss
    else:
        y_pred = pred_trap

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    pred_attack = int(tp + fp)
    pred_benign = int(tn + fn)
    act_attack = int(tp + fn)
    act_benign = int(tn + fp)

    fn_attack = (fn / act_attack) * 100.0 if act_attack else 0.0
    fp_attack = (fp / pred_attack) * 100.0 if pred_attack else 0.0

    fn_benign = (fp / act_benign) * 100.0 if act_benign else 0.0
    fp_benign = (fn / pred_benign) * 100.0 if pred_benign else 0.0

    return {
        "pred_attack": pred_attack,
        "act_attack": act_attack,
        "fn_attack": fn_attack,
        "fp_attack": fp_attack,
        "pred_benign": pred_benign,
        "act_benign": act_benign,
        "fn_benign": fn_benign,
        "fp_benign": fp_benign,
    }


def print_samples(df, label_col: str, benign_name: str, attack_name: str, cols_hint: List[str]) -> None:
    have = set(df.columns)
    cols = [c for c in cols_hint if c in have]
    if len(cols) < 3:
        cols = [c for c in df.columns if c != label_col][:10]
    if label_col not in cols:
        cols.append(label_col)

    y = df[label_col].astype(str).str.strip().str.lower()
    benign_df = df.loc[y == benign_name, cols].head(5)
    attack_df = df.loc[y == attack_name, cols].head(5)

    print(f"\nSample traffic (head 5) - {benign_name}:")
    print("(no rows found)" if len(benign_df) == 0 else benign_df.to_string(index=False))

    print(f"\nSample traffic (head 5) - {attack_name}:")
    print("(no rows found)" if len(attack_df) == 0 else attack_df.to_string(index=False))

# main
def main():
    import argparse
    import numpy as np
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split

    ap = argparse.ArgumentParser(prog="ard-ids.py")
    ap.add_argument("dataset")

    ap.add_argument("--sep", default="auto", help="auto | ';' | ','")
    ap.add_argument("--label-col", default=None, help="label column name (optional)")
    ap.add_argument("--anomaly", type=int, default=None, help="anomaly class code (optional)")

    ap.add_argument("--mi-coverage", type=float, default=0.95)
    ap.add_argument("--topn", type=int, default=None)
    ap.add_argument("--topn-cap", type=int, default=60)
    ap.add_argument("--mi-sample", type=int, default=0, help="MI sample size (0 = use all rows)")

    ap.add_argument("--gmm-components", type=int, default=3)
    ap.add_argument("--gmm-mult", type=float, default=4.0)
    ap.add_argument("--adasyn-ratio", type=float, default=1.0)
    ap.add_argument("--no-adasyn", action="store_true")

    ap.add_argument("--timesteps", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--patience", type=int, default=3)

    ap.add_argument("--final", choices=["gru", "gauss", "trap"], default="trap")
    ap.add_argument("--low", type=float, default=0.45)
    ap.add_argument("--high", type=float, default=0.70)
    ap.add_argument("--sigma", type=float, default=0.07)
    ap.add_argument("--trap-a", type=float, default=0.40)
    ap.add_argument("--trap-b", type=float, default=0.55)
    ap.add_argument("--trap-c", type=float, default=0.65)
    ap.add_argument("--trap-d", type=float, default=0.80)

    args = ap.parse_args()

    t_all0 = time.perf_counter()

    # force full TF/Keras backend init
    warmup_tensorflow_full()

    print(BANNER)
    print("\nWelcome to ARD-IDS!\n")

    (df, used_sep), dt_load = run_step("Dataset Loading", load_dataset, args.dataset, args.sep)
    label_col = guess_label_col(df, args.label_col)

    (X, y_str, feat_cols), dt_parse = run_step("Feature Parsing", parse_features, df, label_col)
    (feat_total,), dt_count = run_step("Feature Counting", lambda cols: (len(cols),), feat_cols)

    total_data = int(len(df))
    print(f"\nTotal data: {total_data}")

    y_str = y_str.astype(str).str.strip().str.lower()
    le = LabelEncoder()
    y_num = le.fit_transform(y_str.values).astype("int32")

    classes = list(le.classes_)
    counts = dict(Counter(y_str.values))

    anomaly_idx = choose_anomaly(classes, counts, args.anomaly)
    anomaly_name = classes[anomaly_idx]
    benign_name = "benign" if "benign" in classes else ("normal" if "normal" in classes else "benign")

    print("\nProcessing:")

    (mi_sorted,), dt_fs = run_step("Feature Selection", lambda: (mi_rank(X, y_str, 42, args.mi_sample),))
    topn_used = adaptive_topn(mi_sorted, args.mi_coverage, args.topn_cap, args.topn)
    selected_cols = mi_sorted.index[:topn_used].tolist()

    X_top = X[selected_cols].astype("float32").values
    X_train, X_test, y_train, y_test = train_test_split(
        X_top, y_num, test_size=0.2, random_state=42, stratify=y_num
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train).astype("float32")
    X_test = sc.transform(X_test).astype("float32")

    ((X_bal, y_bal),), dt_bal = run_step(
        "Balancing Dataset",
        lambda: (balance_dataset(
            X_train, y_train, anomaly_idx,
            args.gmm_components, args.gmm_mult,
            args.adasyn_ratio, (not args.no_adasyn)
        ),)
    )

    (metrics,), dt_learn = run_step(
        "Learning Dataset",
        lambda: (train_and_eval(
            X_bal, y_bal, X_test, y_test, anomaly_idx,
            args.timesteps, args.epochs, args.batch, args.lr, args.patience,
            args.final,
            args.low, args.high, args.sigma,
            args.trap_a, args.trap_b, args.trap_c, args.trap_d
        ),)
    )

    print("---------------------")
    print("Data summary:")

    attack_cnt = int(counts.get(anomaly_name, 0))
    pct_attack = (attack_cnt / total_data) * 100.0 if total_data else 0.0

    print(f"Percentage of {anomaly_name}: {pct_attack:.2f}%\n")
    print(f"Total features: {feat_total}")
    print(f"Top features: {topn_used}\n")

    print("Detection results:")
    print(f"Predicted {anomaly_name}: {metrics['pred_attack']}")
    print(f"Actual {anomaly_name}: {metrics['act_attack']}\n")
    print(f"FN: {metrics['fn_attack']:.2f}%")
    print(f"FP: {metrics['fp_attack']:.2f}%\n")

    print(f"Predicted {benign_name}: {metrics['pred_benign']}")
    print(f"Actual {benign_name}: {metrics['act_benign']}\n")
    print(f"FN: {metrics['fn_benign']:.2f}%")
    print(f"FP: {metrics['fp_benign']:.2f}%")

    cols_hint = [
        "flow_id", "src_ip", "source_ip", "source_port",
        "dst_ip", "destination_ip", "destination_port",
        "proto", "protocol", "timestamp", "flow_duration",
        "total_fwd_packets", "total_backward_packets",
        label_col
    ]
    df_show = df.copy()
    df_show[label_col] = df_show[label_col].astype(str).str.strip().str.lower()
    print_samples(df_show, label_col, benign_name, anomaly_name, cols_hint)

    print("\nDetection complete!")
    dt_all = time.perf_counter() - t_all0
    print(f"Total duration: {fmt_dur(dt_all)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[ABORTED]")
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
