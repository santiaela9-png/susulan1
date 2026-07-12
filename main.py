from pathlib import Path
import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
    adjusted_rand_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def prepare_dirs(base: Path) -> dict:
    """Ensure project directories exist and return their paths.

    Args:
        base: Base project path.

    Returns:
        Dictionary with paths for 'dataset', 'models', 'results', 'images'.
    """
    dirs = {
        "dataset": base / "dataset",
        "models": base / "models",
        "results": base / "results",
        "images": base / "images",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def load_and_save_dataset(dirs: dict) -> pd.DataFrame:
    """Load sklearn breast cancer dataset and save a CSV copy.

    Returns a pandas DataFrame containing features and target.
    """
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    csv_path = dirs["dataset"] / "breast_cancer_wisconsin.csv"
    df.to_csv(csv_path, index=False)
    return df


def exploratory_plots(df: pd.DataFrame, dirs: dict) -> None:
    """Create and save a correlation heatmap and class distribution plot.

    The function keeps plots simple to remain fast and readable.
    """
    # Correlation matrix heatmap
    corr = df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(dirs["images"] / "correlation_matrix.png")
    plt.close()

    # Class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="target", data=df)
    plt.title("Target Class Distribution (0=benign, 1=malignant)")
    plt.tight_layout()
    plt.savefig(dirs["images"] / "class_distribution.png")
    plt.close()


def train_and_evaluate(df: pd.DataFrame, dirs: dict) -> None:
    """Train classifiers, evaluate, save models and results.

    Trains Logistic Regression and Random Forest, records metrics,
    and saves confusion matrix and ROC curve images.
    """
    # Split features and target
    X = df.drop(columns=["target"])  # features
    y = df["target"]

    # Train/test split with stratification for balanced classes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardize features for models that benefit from it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Remove legacy duplicate report files if present
    for legacy in ("report_logreg.csv", "report_rf.csv"):
        try:
            p = dirs["results"] / legacy
            if p.exists():
                p.unlink()
        except Exception:
            pass

    # --- Supervised models with GridSearchCV (cross-validation) ---
    pipelines = {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "knn": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]
        ),
        "random_forest": Pipeline([("clf", RandomForestClassifier(random_state=42))]),
    }

    param_grids = {
        "logistic_regression": {"clf__C": [0.01, 0.1, 1, 10]},
        "knn": {"clf__n_neighbors": [3, 5, 7]},
        "random_forest": {"clf__n_estimators": [50, 100], "clf__max_depth": [None, 5, 10]},
    }

    supervised_metrics = {}
    roc_data = {}

    for name, pipeline in pipelines.items():
        grid = GridSearchCV(pipeline, param_grids[name], cv=5, n_jobs=-1)
        grid.fit(X_train, y_train)

        best = grid.best_estimator_
        # Save cross-validation results
        cv_df = pd.DataFrame(grid.cv_results_)
        cv_df.to_csv(dirs["results"] / f"cv_{name}.csv", index=False)

        # Predictions on test set
        y_pred = best.predict(X_test)
        supervised_metrics[name] = float(accuracy_score(y_test, y_pred))

        # Save classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        pd.DataFrame(report).to_csv(dirs["results"] / f"report_{name}.csv")

        # ROC if probabilities available
        if hasattr(best, "predict_proba"):
            y_prob = best.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_data[name] = (fpr, tpr, auc(fpr, tpr))

        # Save best model
        with open(dirs["models"] / f"{name}.pkl", "wb") as f:
            pickle.dump(best, f)

    # Save supervised metrics summary
    metrics_path = dirs["results"] / "metrics.txt"
    with open(metrics_path, "a") as mf:
        mf.write("\n--- Supervised CV results ---\n")
        for k, v in supervised_metrics.items():
            mf.write(f"{k} accuracy: {v:.4f}\n")

def load_real_dataset(csv_path: str, target_column: str, dirs: dict, drop_cols=None) -> pd.DataFrame:
    """Load a real CSV dataset, perform minimal cleaning, and return DataFrame.

    The returned DataFrame will contain a `target` column used by the
    rest of the pipeline.

    Args:
        csv_path: Path to the CSV file.
        target_column: Name of the target column in the CSV file.
        dirs: Project directories mapping (from `prepare_dirs`).
        drop_cols: Optional list of columns to drop.
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # Drop unwanted columns if provided
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")

    # Basic numeric missing value handling: fill with median
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())

    # Encode object/categorical columns using one-hot encoding (excluding target)
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    obj_cols = [c for c in obj_cols if c != target_column]
    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True)

    # Ensure the target column exists and rename it to `target` for consistency
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in CSV")
    if target_column != "target":
        df = df.rename(columns={target_column: "target"})

    # Save processed copy in dataset folder
    out = Path(dirs["dataset"]) / csv_path.name
    df.to_csv(out, index=False)
    return df
    # Confusion matrix for best supervised model
    best_model_name = max(supervised_metrics, key=supervised_metrics.get)
    with open(dirs["models"] / f"{best_model_name}.pkl", "rb") as f:
        best_model = pickle.load(f)

    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix ({best_model_name})")
    plt.tight_layout()
    plt.savefig(dirs["images"] / "confusion_matrix.png")
    plt.close()

    # ROC curves for supervised models that provide probabilities
    plt.figure(figsize=(6, 5))
    for name, (fpr, tpr, score) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={score:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dirs["images"] / "roc_curve.png")
    plt.close()

    # Feature importances from Random Forest (if available)
    try:
        with open(dirs["models"] / "random_forest.pkl", "rb") as f:
            rf_model = pickle.load(f)
        if hasattr(rf_model.named_steps["clf"], "feature_importances_"):
            importances = rf_model.named_steps["clf"].feature_importances_
            fi = pd.Series(importances, index=X.columns).sort_values(ascending=False)
            fi.head(10).to_csv(dirs["results"] / "feature_importances_top10.csv")

            plt.figure(figsize=(8, 6))
            sns.barplot(x=fi.head(15), y=fi.head(15).index)
            plt.title("Top 15 Feature Importances (Random Forest)")
            plt.tight_layout()
            plt.savefig(dirs["images"] / "feature_importances.png")
            plt.close()
    except Exception:
        pass

    # --- Unsupervised models ---
    unsupervised_results = []
    unsupervised_models = {
        "kmeans": KMeans(n_clusters=2, random_state=42),
        "agglomerative": AgglomerativeClustering(n_clusters=2),
        "dbscan": DBSCAN(eps=1.5, min_samples=5),
    }

    for name, model in unsupervised_models.items():
        # Fit on scaled features
        labels = model.fit_predict(X_train_scaled)

        # Evaluate with Adjusted Rand Index against true labels (on training set)
        ari = float(adjusted_rand_score(y_train, labels))

        # Silhouette score requires at least 2 clusters
        try:
            sil = float(silhouette_score(X_train_scaled, labels))
        except Exception:
            sil = float("nan")

        unsupervised_results.append({"model": name, "ARI": ari, "silhouette": sil})

        # Save model if it is pickle-able (DBSCAN/agg are picklable)
        with open(dirs["models"] / f"unsupervised_{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    pd.DataFrame(unsupervised_results).to_csv(dirs["results"] / "unsupervised_results.csv", index=False)


def main() -> None:
    """Main entry point for the project pipeline."""
    base = Path(__file__).resolve().parent
    dirs = prepare_dirs(base)
    # Parse CLI arguments to allow using a real dataset
    parser = argparse.ArgumentParser(description="Run ML pipeline (optionally with a real CSV).")
    parser.add_argument("--csv", type=str, help="Path to a CSV file to use as dataset (overrides example)")
    parser.add_argument("--target", type=str, default="target", help="Target column name in the CSV")
    parser.add_argument(
        "--drop-cols",
        type=str,
        default=None,
        help="Comma-separated columns to drop from the CSV before processing",
    )
    args = parser.parse_args()

    # Use CSV provided via --csv, else look for example_real.csv, else use sklearn dataset
    if args.csv:
        drop_cols = args.drop_cols.split(",") if args.drop_cols else None
        df = load_real_dataset(args.csv, target_column=args.target, dirs=dirs, drop_cols=drop_cols)
    else:
        example_csv = base / "dataset" / "example_real.csv"
        if example_csv.exists():
            df = load_real_dataset(str(example_csv), target_column="target", dirs=dirs)
        else:
            df = load_and_save_dataset(dirs)

    # Create simple exploratory plots
    exploratory_plots(df, dirs)

    # Train models and save outputs
    train_and_evaluate(df, dirs)


if __name__ == "__main__":
    main()
