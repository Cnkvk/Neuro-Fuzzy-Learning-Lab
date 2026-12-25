"""FNN-DBO / DBOGSO / DBODE benchmark across all 8 datasets (regression & classification)."""
import csv
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from course_core import (
    Config,
    examples,
    prepare_data,
    init_fnn,
    train_fnn,
    train_meta_fnn,
    train_mlp,
    train_random_nn,
    ridge_solve,
    predict,
    classification_metrics,
    rmse,
)
from optimizers import (
    optimizer_dbo,
    optimizer_dbogso,
    optimizer_dbode,
    optimizer_ga,
    optimizer_pso,
)


def fit_predict_ridge(Xtr, ytr, Xval, yval, Xte, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    """Baseline 1: Ridge regression with validation-based regularization selection."""
    Atr = np.c_[np.ones((len(Xtr), 1)), Xtr]
    Aval = np.c_[np.ones((len(Xval), 1)), Xval]
    Ate = np.c_[np.ones((len(Xte), 1)), Xte]

    best_err, best_w = float("inf"), None
    for lam in lams:
        w = ridge_solve(Atr, ytr, lam)
        err = rmse(Aval @ w, yval)
        if err < best_err:
            best_err, best_w = err, w
    return Ate @ best_w


def fit_predict_knn(Xtr, ytr, Xval, yval, Xte, ks=(3, 5, 7, 9)):
    """Baseline 2: k-Nearest Neighbors with validation-based k selection."""
    Xtr_arr = np.asarray(Xtr, dtype=float)
    Xval_arr = np.asarray(Xval, dtype=float)
    Xte_arr = np.asarray(Xte, dtype=float)
    ytr_arr = np.asarray(ytr, dtype=float)
    yval_arr = np.asarray(yval, dtype=float)

    def _knn_predict(X_query, k):
        dists = np.linalg.norm(X_query[:, None, :] - Xtr_arr[None, :, :], axis=2)
        nn_idx = np.argsort(dists, axis=1)[:, :k]
        preds = np.mean(ytr_arr[nn_idx], axis=1)
        if ytr_arr.ndim == 2 and ytr_arr.shape[1] > 1:
            return preds
        return preds.reshape(-1, 1)

    best_err, best_k = float("inf"), ks[0]
    for k in ks:
        k_eff = min(k, len(Xtr_arr))
        val_pred = _knn_predict(Xval_arr, k_eff)
        err = rmse(val_pred.ravel(), yval_arr.ravel())
        if err < best_err:
            best_err, best_k = err, k_eff

    return _knn_predict(Xte_arr, best_k)


def _extract_model(res):
    return res[0] if isinstance(res, tuple) else res


def regression_metrics_full(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse_val = float(rmse(y_pred, y_true))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return dict(mae=mae, rmse=rmse_val, r2=r2)


def classification_metrics_full(y_true, pred_scores, classes):
    base = classification_metrics(y_true, pred_scores, classes)

    y_true_arr = np.asarray(y_true).ravel()
    classes_arr = np.asarray(classes)
    pred_idx = np.argmax(pred_scores, axis=1)
    y_pred_arr = classes_arr[pred_idx]

    k = len(classes_arr)
    cm = np.zeros((k, k), dtype=int)
    for idx_t, ct in enumerate(classes_arr):
        for idx_p, cp in enumerate(classes_arr):
            cm[idx_t, idx_p] = int(np.sum((y_true_arr == ct) & (y_pred_arr == cp)))

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp

    precision_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)

    base["macro_precision"] = float(np.mean(precision_c))
    base["macro_recall"] = float(np.mean(recall_c))
    base["confusion_matrix_verified"] = cm
    return base


def plot_convergence(histories, dataset_name, seed, out_dir):
    plt.figure(figsize=(7, 4.5))
    for label, hist in histories.items():
        evals = np.arange(1, len(hist) + 1)
        plt.plot(evals, hist, linewidth=2, label=label)
    plt.xlabel("Function Evaluations (FEs)")
    plt.ylabel("Best Validation RMSE")
    plt.title(f"Convergence Curve — {dataset_name} (seed={seed})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"convergence_{dataset_name}_seed{seed}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"  -> Plot saved: {out_path}")


def plot_confusion_matrix(cm, classes, model_name, dataset_name, seed, out_dir):
    cm = np.asarray(cm)
    labels = [str(c) for c in classes]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name} ({dataset_name}, seed={seed})")

    max_val = float(np.max(cm)) if cm.size > 0 else 0.0
    thresh = max_val / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    safe_model = model_name.lower().replace("-", "_")
    out_path = os.path.join(out_dir, f"cm_{safe_model}_{dataset_name}_seed{seed}.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  -> Confusion matrix plot saved: {out_path}")


def plot_mean_convergence(runs, dataset_name, out_dir):
    """Mean best-so-far validation RMSE over all seeds, with a +/-1 std band."""
    plt.figure(figsize=(7, 4.5))
    for label, hists in runs.items():
        h = np.vstack(hists)
        mean = h.mean(axis=0)
        std = h.std(axis=0, ddof=1) if len(h) > 1 else np.zeros_like(mean)
        evals = np.arange(1, h.shape[1] + 1)
        line, = plt.plot(evals, mean, linewidth=2, label=label)
        plt.fill_between(evals, mean - std, mean + std, color=line.get_color(), alpha=0.12)
    plt.xlabel("Function Evaluations (FEs)")
    plt.ylabel("Best Validation RMSE (normalized targets)")
    n_runs = len(next(iter(runs.values())))
    plt.title(f"Mean Convergence — {dataset_name} ({n_runs} seeds)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"convergence_mean_{dataset_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  -> Plot saved: {out_path}")


def plot_mean_confusion(cms, classes, model_name, dataset_name, out_dir):
    """Row-normalized (%) confusion matrix pooled over all seeds."""
    total = np.sum(cms, axis=0).astype(float)
    pct = 100.0 * total / np.maximum(total.sum(axis=1, keepdims=True), 1)
    labels = [f"{c:g}" for c in classes]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    fig.colorbar(im, ax=ax, label="% of true class")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} — {dataset_name} (mean of {len(cms)} seeds)")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            ax.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center",
                    color="white" if pct[i, j] > 50 else "black")
    fig.tight_layout()
    safe_model = model_name.lower().replace("-", "_")
    out_path = os.path.join(out_dir, f"cm_mean_{safe_model}_{dataset_name}.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  -> Confusion matrix plot saved: {out_path}")


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(run_multi_seed=True, save_plots_for_all_seeds=False):
    out_dir = "results_dbo_all"
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config.for_profile('repeated')  # seeds 11-20
    all_datasets = list(examples())
    expected_order = [
        "energy_heating", "airfoil", "yacht", "concrete",
        "wine", "seeds", "sonar", "iris",
    ]
    dataset_map = {ex["name"]: ex for ex in all_datasets}
    selected_datasets = [dataset_map[k] for k in expected_order if k in dataset_map]
    # Add any extra datasets returned by examples() if present
    seen = {ex["name"] for ex in selected_datasets}
    selected_datasets.extend([ex for ex in all_datasets if ex["name"] not in seen])

    if not selected_datasets:
        raise ValueError(f"No datasets found in examples(): {[ex['name'] for ex in all_datasets]}")

    seeds = list(cfg.seeds) if run_multi_seed else [cfg.seeds[0]]
    primary_seed = cfg.seeds[0]
    summary_rows = []
    all_histories = {}  # dataset -> model -> one history per seed
    all_confusions = {}  # (dataset, model) -> (classes, one matrix per seed)

    for seed in seeds:
        for ex in selected_datasets:
            print(f"\n=== Dataset: {ex['name']} ({ex['task']}) | Seed: {seed} ===")
            data = prepare_data(**{k: v for k, v in ex.items() if k != "name"})
            Xtr, ytr = data["Xtrain"], data["ytrain"]
            Xval, yval = data["Xval"], data["yval"]
            Xte, yte = data["Xtest"], data["ytest"]
            histories = {}

            def _record(model_name, raw_pred, elapsed, evals=""):
                pred = raw_pred * data["ystd"] + data["ymean"]
                row = dict(
                    dataset=ex["name"],
                    task=ex["task"],
                    seed=seed,
                    model=model_name,
                    mae="",
                    rmse="",
                    r2="",
                    accuracy="",
                    macro_precision="",
                    macro_recall="",
                    macro_f1="",
                    evals=evals,
                    time_sec=round(elapsed, 4),
                )
                if ex["task"] == "classification":
                    m = classification_metrics_full(yte, pred, data["classes"])
                    row.update(
                        accuracy=round(float(m.get("accuracy", np.nan)), 4),
                        macro_precision=round(float(m["macro_precision"]), 4),
                        macro_recall=round(float(m["macro_recall"]), 4),
                        macro_f1=round(float(m.get("macro_f1", np.nan)), 4),
                    )
                    print(
                        f"  {model_name:10s} | Acc={row['accuracy']:.4f} "
                        f"| MacroP={row['macro_precision']:.4f} "
                        f"| MacroR={row['macro_recall']:.4f} "
                        f"| MacroF1={row['macro_f1']:.4f} "
                        f"| Time={elapsed:.2f}s"
                    )
                    if model_name in ("FNN-DBO", "FNN-DBOGSO", "FNN-DBODE"):
                        all_confusions.setdefault(
                            (ex["name"], model_name), (data["classes"], [])
                        )[1].append(m["confusion_matrix_verified"])
                        if save_plots_for_all_seeds or seed == primary_seed:
                            plot_confusion_matrix(
                                m["confusion_matrix_verified"],
                                data["classes"],
                                model_name,
                                ex["name"],
                                seed,
                                out_dir,
                            )
                else:
                    m = regression_metrics_full(yte, pred)
                    row.update(
                        mae=round(float(m["mae"]), 4),
                        rmse=round(float(m["rmse"]), 4),
                        r2=round(float(m["r2"]), 4),
                    )
                    print(
                        f"  {model_name:10s} | MAE={row['mae']:.4f} "
                        f"| RMSE={row['rmse']:.4f} "
                        f"| R2={row['r2']:.4f} "
                        f"| Time={elapsed:.2f}s"
                    )
                summary_rows.append(row)

            # 1) Baseline models
            t0 = time.perf_counter()
            _record("Ridge", fit_predict_ridge(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            _record("kNN", fit_predict_knn(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

            # 2) Standalone neural networks
            t0 = time.perf_counter()
            m_mlp = _extract_model(train_mlp(Xtr, ytr, Xval, yval, cfg, seed))
            _record("MLP", predict(m_mlp, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_elm = _extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=False))
            _record("ELM", predict(m_elm, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_rvfl = _extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=True))
            _record("RVFL", predict(m_rvfl, Xte), time.perf_counter() - t0)

            # 3) Gradient-trained FNN (ANFIS) on the same initial structure
            init_base = init_fnn(Xtr, cfg.rules, 1, seed)
            t0 = time.perf_counter()
            m_anfis = _extract_model(train_fnn(init_base, Xtr, ytr, Xval, yval, cfg))
            _record("ANFIS", predict(m_anfis, Xte), time.perf_counter() - t0)

            # 4) Metaheuristic-trained FNN models sharing initial state and budget
            for name, opt_fn in [
                ("FNN-DBO", optimizer_dbo),
                ("FNN-DBOGSO", optimizer_dbogso),
                ("FNN-DBODE", optimizer_dbode),
                ("FNN-GA", optimizer_ga),
                ("FNN-PSO", optimizer_pso),
            ]:
                initial = init_fnn(Xtr, cfg.rules, 1, seed)
                t0 = time.perf_counter()
                model, search = train_meta_fnn(
                    initial, Xtr, ytr, Xval, yval, cfg, seed, opt_fn
                )
                elapsed = time.perf_counter() - t0
                histories[name] = search["history"]
                all_histories.setdefault(ex["name"], {}).setdefault(name, []).append(
                    search["history"]
                )
                _record(name, predict(model, Xte), elapsed, evals=search["evals"])

            if save_plots_for_all_seeds or seed == primary_seed:
                plot_convergence(histories, ex["name"], seed, out_dir)

    for dataset_name, runs in all_histories.items():
        plot_mean_convergence(runs, dataset_name, out_dir)
    for (dataset_name, model_name), (classes, cms) in all_confusions.items():
        plot_mean_confusion(cms, classes, model_name, dataset_name, out_dir)

    raw_csv = os.path.join(out_dir, "summary_results_raw.csv")
    _write_csv(raw_csv, summary_rows)
    print(f"\nSaved raw results: {raw_csv}")

    metric_cols = [
        "mae", "rmse", "r2", "accuracy",
        "macro_precision", "macro_recall", "macro_f1", "time_sec",
    ]
    grouped = {}
    for row in summary_rows:
        key = (row["dataset"], row["task"], row["model"])
        grouped.setdefault(key, {c: [] for c in metric_cols})
        for c in metric_cols:
            if row[c] != "":
                grouped[key][c].append(float(row[c]))

    agg_rows = []
    for (dataset, task, model), vals in grouped.items():
        agg = dict(dataset=dataset, task=task, model=model, n_seeds=len(seeds))
        for c in metric_cols:
            arr = np.asarray(vals[c], dtype=float)
            if len(arr) > 0:
                agg[f"{c}_mean"] = round(float(np.mean(arr)), 4)
                agg[f"{c}_std"] = round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4)
            else:
                agg[f"{c}_mean"] = ""
                agg[f"{c}_std"] = ""
        agg_rows.append(agg)

    agg_csv = os.path.join(out_dir, "summary_results_mean_std.csv")
    _write_csv(agg_csv, agg_rows)
    print(f"Saved aggregated mean/std results: {agg_csv}")


if __name__ == "__main__":
    main(run_multi_seed=True, save_plots_for_all_seeds=False)
