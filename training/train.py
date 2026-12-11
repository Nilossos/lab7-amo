import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA = Path(__file__).parent / "data" / "titanic_train.csv"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
NAME = "titanic-survival"
SEED = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5
MODELS = {
    "logreg": LogisticRegression(max_iter=1000, random_state=SEED),
    "forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=SEED),
}


def train(architecture):
    data = pd.read_csv(DATA)
    features = data[FEATURES].astype({column: "float64" for column in NUMERIC})
    x_train, x_test, y_train, y_test = train_test_split(
        features, data["Survived"], test_size=TEST_SIZE, random_state=SEED,
        stratify=data["Survived"],
    )
    estimator = MODELS[architecture]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("sex", OneHotEncoder(handle_unknown="ignore"), ["Sex"]),
    ])
    model = make_pipeline(preprocess, estimator).fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }
    params = {
        **estimator.get_params(),
        "architecture": architecture,
        "test_size": TEST_SIZE,
        "threshold": THRESHOLD,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }
    return model, x_test, metrics, params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("architecture", choices=MODELS)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--export", type=Path)
    output.add_argument("--register", action="store_true")
    args = parser.parse_args()
    model, x_test, metrics, params = train(args.architecture)
    result = {"params": params, "metrics": metrics}
    if args.export:
        joblib.dump(model, args.export)
    else:
        import mlflow
        from mlflow.models import infer_signature

        mlflow.set_experiment("titanic-logs")
        with mlflow.start_run(run_name=args.architecture) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            example = x_test.dropna().head(5)
            info = mlflow.sklearn.log_model(
                model, name="model", registered_model_name=NAME,
                signature=infer_signature(example, model.predict(example)),
                input_example=example,
            )
            result.update(run_id=run.info.run_id, version=info.registered_model_version)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
