from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


# ----------------------------- Пути -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LABELED_NAME = "final_labeled_dataset_v6.csv"


def find_labeled_file(preferred: str | None = None) -> Path:
    """Ищет final_labeled_dataset_v6.csv: сначала в корне проекта, потом в data/."""
    if preferred:
        p = Path(preferred)
        if not p.is_absolute():
            # пробуем относительно cwd и относительно корня проекта
            for base in (Path.cwd(), PROJECT_ROOT):
                cand = base / p
                if cand.exists():
                    return cand
        elif p.exists():
            return p
        raise FileNotFoundError(f"Указанный файл не найден: {preferred}")

    candidates = [
        PROJECT_ROOT / LABELED_NAME,            # корень проекта (приоритет)
        Path.cwd() / LABELED_NAME,              # откуда запущен скрипт
        DATA_DIR / LABELED_NAME,                # старый путь
        PROJECT_ROOT / "eda" / LABELED_NAME,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Не найден {LABELED_NAME}. Положите его рядом с train_models.py "
        f"({PROJECT_ROOT}) или в data/, либо передайте --data путь."
    )


# ----------------------------- Загрузка -----------------------------

def load_labeled(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"message", "message_clean", "target"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В {path} отсутствуют столбцы: {sorted(missing)}")
    df["message_clean"] = df["message_clean"].fillna("").astype(str)
    df["message"] = df["message"].fillna("").astype(str)
    df["target"] = df["target"].astype(int)
    return df


def load_unlabeled_from_data() -> pd.DataFrame | None:
    """
    Объединяет data/combined.csv + data/lolru2500*.csv.
    Возвращает DataFrame с колонкой message_clean (или message), либо None.
    """
    if not DATA_DIR.exists():
        return None

    files = sorted(DATA_DIR.glob("*.csv"))
    # исключаем возможный размеченный файл, если он всё ещё там
    files = [f for f in files if f.name != LABELED_NAME]
    if not files:
        return None

    frames = []
    for p in files:
        try:
            d = pd.read_csv(p)
        except Exception as e:
            print(f"[!] Не удалось прочитать {p.name}: {e}")
            continue

        # определяем текстовую колонку
        text_col = None
        for c in ("message_clean", "message", "text", "content"):
            if c in d.columns:
                text_col = c
                break
        if text_col is None:
            continue

        out = pd.DataFrame({
            "source_file": p.name,
            "message_clean": d[text_col].fillna("").astype(str),
        })
        if "target" in d.columns:
            out["target"] = pd.to_numeric(d["target"], errors="coerce")
        frames.append(out)

    if not frames:
        return None

    merged = pd.concat(frames, ignore_index=True)
    merged["message_clean"] = (
        merged["message_clean"].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    merged = merged[merged["message_clean"].str.len() > 0]
    merged = merged.drop_duplicates(subset=["message_clean"]).reset_index(drop=True)
    return merged


# ----------------------------- Метрики -----------------------------

def best_threshold_by_f1(y_true: np.ndarray, proba: np.ndarray):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    idx = int(np.argmax(f1s[:-1]))
    return float(thr[idx]), float(f1s[idx]), prec, rec


def evaluate(name: str, y_true: np.ndarray, proba: np.ndarray) -> dict:
    thr, best_f1, _, _ = best_threshold_by_f1(y_true, proba)
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_true, pred)
    return {
        "model": name,
        "threshold_best_f1": thr,
        "f1_at_best": best_f1,
        "f1_at_0.5": float(f1_score(y_true, (proba >= 0.5).astype(int))),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision_at_best": float(y_true[pred == 1].sum() / max(pred.sum(), 1)),
        "recall_at_best": float(y_true[pred == 1].sum() / max(y_true.sum(), 1)),
        "confusion_at_best": cm.tolist(),
    }


# ----------------------------- Модели -----------------------------

def build_models() -> dict:
    models = {
        "logreg_balanced": LogisticRegression(
            max_iter=3000, class_weight="balanced",
            C=1.0, solver="liblinear",
        ),
        "linear_svc_balanced": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=1.0),
            cv=3, method="sigmoid",
        ),
    }
    if HAS_LGBM:
        models["lgbm"] = LGBMClassifier(
            n_estimators=400, learning_rate=0.05,
            num_leaves=31, class_weight="balanced",
            n_jobs=-1, random_state=42,
        )
    if HAS_CATBOOST:
        models["catboost"] = CatBoostClassifier(
            iterations=400, learning_rate=0.05, depth=6,
            auto_class_weights="Balanced",
            verbose=False, random_seed=42,
        )
    return models


# ----------------------------- Обучение -----------------------------

def train_and_eval(df: pd.DataFrame, out_dir: Path, n_splits: int = 5):
    out_dir.mkdir(parents=True, exist_ok=True)

    X_text = df["message_clean"].values
    y = df["target"].values

    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2),
        min_df=2, max_features=50_000, sublinear_tf=True,
    )
    X = vec.fit_transform(X_text)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results, probas = [], {}
    models = build_models()

    for name, clf in models.items():
        t0 = time.time()
        try:
            if name in ("lgbm", "catboost"):
                selector = SelectKBest(chi2, k=min(2000, X.shape[1]))
                X_model = selector.fit_transform(X, y)
                proba = cross_val_predict(
                    clf, X_model, y, cv=skf,
                    method="predict_proba", n_jobs=-1,
                )[:, 1]
            else:
                proba = cross_val_predict(
                    clf, X, y, cv=skf,
                    method="predict_proba", n_jobs=-1,
                )[:, 1]

            res = evaluate(name, y, proba)
            res["train_seconds"] = round(time.time() - t0, 1)
            results.append(res)
            probas[name] = proba

            print(f"\n=== {name} ===")
            print(json.dumps({k: v for k, v in res.items() if k != "confusion_at_best"},
                             indent=2, ensure_ascii=False))
            print(classification_report(
                y, (proba >= res["threshold_best_f1"]).astype(int),
                digits=3, target_names=["0 тема", "1 флуд"],
            ))
        except Exception as e:
            print(f"[!] Модель {name} упала: {e}")

    if not results:
        raise RuntimeError("Ни одна модель не обучилась.")

    summary = pd.DataFrame(results).sort_values("f1_at_best", ascending=False)
    summary.to_csv(out_dir / "metrics_cv.csv", index=False)
    (out_dir / "training_meta.json").write_text(
        json.dumps({
            "dataset": str(Path(LABELED_NAME)),
            "n_rows": int(len(df)),
            "n_splits": n_splits,
            "class_counts": df["target"].value_counts().to_dict(),
            "results": results,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== Сводка ===")
    print(summary[["model", "f1_at_best", "pr_auc", "roc_auc"]].to_string(index=False))

    # Лучшая модель
    best_row = summary.iloc[0]
    best_name = best_row["model"]
    best_thr = float(best_row["threshold_best_f1"])
    print(f"\nЛучшая модель: {best_name}, порог: {best_thr:.3f}")

    # PR-кривая лучшей модели
    prec, rec, _ = precision_recall_curve(y, probas[best_name])
    plt.figure(figsize=(6, 4))
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR-кривая: {best_name} (PR-AUC={best_row['pr_auc']:.3f})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curve_best.png", dpi=150)
    plt.close()

    # Дообучение лучшей модели на всём датасете + сохранение
    bundle = {"vectorizer": vec, "threshold": best_thr, "name": best_name}
    if best_name in ("lgbm", "catboost"):
        selector = SelectKBest(chi2, k=min(2000, X.shape[1])).fit(X, y)
        X_final = selector.transform(X)
        bundle["selector"] = selector
    else:
        X_final = X

    final_clf = build_models()[best_name].fit(X_final, y)
    bundle["model"] = final_clf

    model_path = out_dir / f"best_model_{best_name}.joblib"
    joblib.dump(bundle, model_path)
    print(f"Модель сохранена: {model_path}")

    # OOF-предсказания лучшей модели
    preds = pd.DataFrame({
        "message_clean": df["message_clean"].values,
        "target": y,
        "proba": probas[best_name],
        "pred_best": (probas[best_name] >= best_thr).astype(int),
    })
    preds.to_csv(out_dir / "preds_best.csv", index=False)

    return bundle


# ----------------------------- Инференс на unlabeled -----------------------------

def predict_unlabeled(bundle: dict, out_dir: Path):
    merged = load_unlabeled_from_data()
    if merged is None:
        print("В data/ нет CSV для объединения — пропускаем инференс.")
        return

    merged.to_csv(out_dir / "dataset_merged_clean.csv", index=False)
    print(f"Объединённый датасет: {len(merged):,} строк → dataset_merged_clean.csv")

    X = bundle["vectorizer"].transform(merged["message_clean"].values)
    if "selector" in bundle:
        X = bundle["selector"].transform(X)

    proba = bundle["model"].predict_proba(X)[:, 1]
    pred = (proba >= bundle["threshold"]).astype(int)

    out = merged[["source_file", "message_clean"]].copy()
    out["proba"] = proba
    out["pred"] = pred
    out.to_csv(out_dir / "unlabeled_predictions.csv", index=False)
    print(f"Предсказания: {len(out):,} строк → unlabeled_predictions.csv")
    print(f"Доля предсказанного флуда: {pred.mean()*100:.2f}%")


# ----------------------------- CLI -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None,
                    help="Путь к размеченному CSV (по умолчанию ищется автоматически)")
    ap.add_argument("--out", type=str, default=None,
                    help="Папка артефактов (по умолчанию artifacts/ рядом со скриптом)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None,
                    help="Ограничить число строк для быстрого прогона")
    ap.add_argument("--no-merge", action="store_true",
                    help="Не объединять data/*.csv и не делать инференс")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = find_labeled_file(args.data)
    print(f"Проект:    {PROJECT_ROOT}")
    print(f"Данные:    {data_path.resolve()}")
    print(f"Артефакты: {out_dir.resolve()}")

    df = load_labeled(data_path)
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=42).reset_index(drop=True)
    print(f"Строк: {len(df):,}, классы: {df['target'].value_counts().to_dict()}")

    bundle = train_and_eval(df, out_dir, n_splits=args.folds)

    if not args.no_merge:
        predict_unlabeled(bundle, out_dir)

    print("\nГотово.")


if __name__ == "__main__":
    main()