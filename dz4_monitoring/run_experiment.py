"""Воспроизводимый эксперимент: CatBoost, дрифт и fairness."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ".runtime" / "output"
SEED = 42
F1_THRESHOLD = 0.75


def load_data():
    source = ROOT / "data/credit-g.csv"
    metadata = json.loads(
        (ROOT / "data/source.json").read_text(encoding="utf-8")
    )
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError(
            "Контрольная сумма датасета не совпадает с data/source.json"
        )
    data = pd.read_csv(source)
    if len(data) != 1000 or data.isna().any().any():
        raise ValueError("Неверное число строк или пропуски в German Credit")
    data["target"] = data.pop("class").map({"good": 1, "bad": 0})
    data["sex"] = data["personal_status"].str.split().str[0]
    if not set(data.sex) == {"male", "female"} or data.target.isna().any():
        raise ValueError("Неизвестные значения пола или класса")
    return data.drop(columns="personal_status"), metadata


def split_data(data):
    train, rest = train_test_split(
        data, test_size=0.5, stratify=data.target, random_state=SEED
    )
    reference, baseline = train_test_split(
        rest, test_size=0.6, stratify=rest.target, random_state=SEED + 1
    )
    assert not (
        set(train.index) & set(reference.index)
        or set(train.index) & set(baseline.index)
        or set(reference.index) & set(baseline.index)
    )
    return train, reference, baseline


def make_scenarios(baseline):
    # Отбор без замены, метки сохраняются.
    bad = baseline[baseline.target == 0]
    good = baseline[baseline.target == 1].sample(
        n=round(len(bad) * 0.3 / 0.7), random_state=SEED
    )
    class_only = pd.concat([bad, good]).sort_index()
    drifted = class_only.copy()
    drifted["age"] += 5
    return {"baseline": baseline.copy(), "drifted": drifted}


def fairness(data, predictions):
    groups = {}
    predictions = np.asarray(predictions).ravel().astype(int)
    for sex in ("female", "male"):
        mask = data.sex.eq(sex).to_numpy()
        y, pred = data.target.to_numpy()[mask], predictions[mask]
        tn, fp, fn, tp = (
            confusion_matrix(y, pred, labels=[0, 1]).ravel()
            if len(y)
            else (0, 0, 0, 0)
        )
        groups[sex] = {
            "n": int(mask.sum()),
            "positive_n": int(tp + fn),
            "negative_n": int(tn + fp),
            "selection_rate": float(pred.mean()) if len(pred) else None,
            "tpr": float(tp / (tp + fn)) if tp + fn else None,
            "fpr": float(fp / (fp + tn)) if fp + tn else None,
            "f1": float(f1_score(y, pred, zero_division=0))
            if len(y)
            else None,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }

    def gap(metric):
        values = [g[metric] for g in groups.values()]
        return (
            float(abs(values[0] - values[1])) if None not in values else None
        )

    rates = [g["selection_rate"] for g in groups.values()]
    return {
        "groups": groups,
        "demographic_parity_difference": gap("selection_rate"),
        "equal_opportunity_difference": gap("tpr"),
        "equalized_odds_difference": max(gap("tpr"), gap("fpr"))
        if gap("tpr") is not None and gap("fpr") is not None
        else None,
        "demographic_parity_ratio": min(rates) / max(rates)
        if None not in rates and max(rates) > 0
        else None,
    }


def evaluate(data, model, features):
    pred = model.predict(data[features]).ravel().astype(int)
    return {
        "n": len(data),
        "good_share": float(data.target.mean()),
        "age_mean": float(data.age.mean()),
        "f1": float(f1_score(data.target, pred)),
        "accuracy": float(accuracy_score(data.target, pred)),
        "confusion_matrix": confusion_matrix(
            data.target, pred, labels=[0, 1]
        ).tolist(),
        "fairness": fairness(data, pred),
    }


def drift_report(reference, current, features, categorical, name):
    cols = features + ["target"]
    definition = DataDefinition(
        numerical_columns=[c for c in features if c not in categorical],
        categorical_columns=categorical + ["target"],
    )
    report = Report(
        [
            ValueDrift(column="age", method="ks", threshold=0.05),
            ValueDrift(column="target", method="chisquare", threshold=0.05),
        ],
        include_tests=True,
    )
    snapshot = report.run(
        current_data=Dataset.from_pandas(current[cols], definition),
        reference_data=Dataset.from_pandas(reference[cols], definition),
    )
    snapshot.save_html(str(OUT / f"evidently_{name}.html"))
    raw = json.loads(snapshot.json())
    (OUT / f"evidently_{name}.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    selected = {}
    for metric in raw["metrics"]:
        config = metric.get("config", {})
        if config.get("type", "").endswith(":ValueDrift") and config.get(
            "method"
        ) in ("ks", "chisquare"):
            p = float(metric["value"])
            selected[config["column"]] = {
                "p_value": p,
                "method": config["method"],
                "detected": p < 0.05,
            }
    return selected


def main():
    os.environ.setdefault("DO_NOT_TRACK", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    data, source = load_data()
    train, reference, baseline = split_data(data)
    features = [c for c in data if c not in ("sex", "target")]
    categorical = list(train[features].select_dtypes("object").columns)
    model = CatBoostClassifier(
        iterations=350,
        depth=5,
        learning_rate=0.05,
        random_seed=SEED,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(train[features], train.target, cat_features=categorical)
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "seed": SEED,
        "positive_class": "good",
        "f1_threshold": F1_THRESHOLD,
        "features": features,
        "categorical_features": categorical,
        "split_indices": {
            "train": train.index.tolist(),
            "reference": reference.index.tolist(),
            "baseline": baseline.index.tolist(),
        },
        "reference": evaluate(reference, model, features),
        "scenarios": {},
    }
    for name, frame in make_scenarios(baseline).items():
        result = evaluate(frame, model, features)
        result["row_indices"] = frame.index.tolist()
        result["drift"] = drift_report(
            reference, frame, features, categorical, name
        )
        results["scenarios"][name] = result
        print(
            f"{name:12s} n={len(frame):3d} F1={result['f1']:.4f} "
            f"p(age)={result['drift']['age']['p_value']:.3g} "
            f"p(target)={result['drift']['target']['p_value']:.3g}"
        )
    (OUT / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name in ("baseline", "drifted"):
        print(f"\nFairness: {name}")
        group_metrics = results["scenarios"][name]["fairness"]
        for sex, group in group_metrics["groups"].items():
            print(
                f"  {sex:6}: n={group['n']}, F1={group['f1']:.3f}, "
                f"TPR={group['tpr']:.3f}, FPR={group['fpr']:.3f}, "
                f"selection={group['selection_rate']:.3f}"
            )
        print("  DP:", group_metrics["demographic_parity_difference"])
        print("  EO:", group_metrics["equal_opportunity_difference"])


if __name__ == "__main__":
    main()
