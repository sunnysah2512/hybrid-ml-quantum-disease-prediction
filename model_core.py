from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

try:
    import shap
except Exception:
    shap = None

try:
    import pennylane as qml
except Exception:
    qml = None


DEMO_TARGET = "disease"
DEFAULT_RANDOM_STATE = 42

FEATURE_HELP = {
    "age": "Age in years.",
    "gender": "Patient gender as recorded in the dataset.",
    "sex": "Patient sex as recorded in the dataset.",
    "body_temperature": "Body temperature, typically in degrees Fahrenheit or Celsius according to your dataset.",
    "temperature": "Body temperature according to your dataset.",
    "blood_pressure": "Blood pressure value or encoded category according to your dataset.",
    "systolic_bp": "Systolic blood pressure in mmHg.",
    "diastolic_bp": "Diastolic blood pressure in mmHg.",
    "oxygen_level": "Blood oxygen saturation (SpO2) percentage.",
    "spo2": "Blood oxygen saturation (SpO2) percentage.",
    "heart_rate": "Heart rate in beats per minute.",
    "max_heart_rate": "Maximum heart rate according to the dataset.",
    "cholesterol": "Cholesterol measurement according to the dataset.",
    "blood_sugar": "Blood glucose / sugar measurement according to the dataset.",
    "glucose": "Blood glucose measurement according to the dataset.",
    "bmi": "Body Mass Index.",
    "fever": "Whether fever is present, if represented in the dataset.",
    "cough": "Whether cough is present, if represented in the dataset.",
    "headache": "Whether headache is present, if represented in the dataset.",
    "fatigue": "Whether fatigue is present, if represented in the dataset.",
    "chest_pain": "Whether chest pain is present, if represented in the dataset.",
    "shortness_of_breath": "Whether shortness of breath is present, if represented in the dataset.",
    "smoking": "Smoking status according to the dataset.",
}


@dataclass
class ModelBundle:
    target: str
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    preprocessor: Any
    label_encoder: LabelEncoder
    logistic_regression: Any
    random_forest: Any
    xgboost: Any
    voting_classifier: Any
    metrics: dict[str, dict[str, Any]]
    quantum_enabled: bool
    quantum_model: Any
    feature_min: dict[str, float]
    feature_max: dict[str, float]
    training_rows: int
    test_rows: int
    quantum_rows: int
    random_state: int = DEFAULT_RANDOM_STATE


def _make_ohe() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _make_ohe()),
                    ]
                ),
                categorical,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop"), numeric, categorical


def _metric_dict(y_true, y_pred) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _safe_xgb(n_classes: int, seed: int) -> XGBClassifier:
    # Integer labels make XGBoost multiclass training reliable.
    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    kwargs = dict(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=seed,
        n_jobs=2,
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        objective=objective,
    )
    if n_classes > 2:
        kwargs["num_class"] = n_classes
    return XGBClassifier(**kwargs)


def _quantum_states(X_scaled: np.ndarray, n_qubits: int = 4) -> np.ndarray:
    if qml is None:
        raise ImportError("PennyLane is not installed. Install the project requirements first.")

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def state_circuit(features):
        qml.AngleEmbedding(features, wires=range(n_qubits), rotation="Y")
        for i in range(n_qubits):
            qml.RY(0.35 * features[i], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[n_qubits - 1, 0])
        return qml.state()

    states = [np.asarray(state_circuit(x), dtype=np.complex128) for x in X_scaled]
    return np.asarray(states)


def _quantum_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # Fidelity-style kernel: |<psi(a)|psi(b)>|^2.
    overlaps = A.conj() @ B.T
    return np.abs(overlaps) ** 2


def train_quantum_kernel(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42, max_rows: int = 250) -> dict[str, Any]:
    if qml is None:
        raise ImportError("PennyLane is not installed.")

    if len(X_train) > max_rows:
        # Stratified subsampling keeps rare disease classes represented in the quantum subset.
        from sklearn.model_selection import train_test_split as _tts
        X_train, _, y_train, _ = _tts(
            X_train, y_train, train_size=max_rows, stratify=y_train, random_state=seed
        )

    n_qubits = 4
    q_scaler = StandardScaler()
    X4 = q_scaler.fit_transform(X_train)
    X4 = np.tanh(X4) * np.pi  # map to a bounded angular range
    if X4.shape[1] < n_qubits:
        pad = np.zeros((len(X4), n_qubits - X4.shape[1]))
        X4 = np.hstack([X4, pad])
    elif X4.shape[1] > n_qubits:
        # PCA is only needed when the preprocessed feature space is larger than 4.
        from sklearn.decomposition import PCA
        q_scaler = Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_qubits, random_state=seed)),
        ])
        X4 = q_scaler.fit_transform(X_train)
        X4 = np.tanh(X4) * np.pi

    states = _quantum_states(X4, n_qubits=n_qubits)
    K = _quantum_kernel(states, states)
    svc = SVC(kernel="precomputed", probability=True, class_weight="balanced", random_state=seed)
    svc.fit(K, y_train)
    return {
        "svc": svc,
        "q_scaler": q_scaler,
        "train_states": states,
        "n_qubits": n_qubits,
    }


def quantum_predict(bundle_q: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if qml is None:
        raise ImportError("PennyLane is not installed.")
    svc = bundle_q["svc"]
    q_scaler = bundle_q["q_scaler"]
    X4 = q_scaler.transform(X)
    X4 = np.tanh(X4) * np.pi
    states = _quantum_states(X4, n_qubits=bundle_q["n_qubits"])
    K = _quantum_kernel(states, bundle_q["train_states"])
    return svc.predict(K), svc.predict_proba(K)


def train_all(df: pd.DataFrame, target: str, enable_quantum: bool = True, seed: int = 42) -> ModelBundle:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")

    work = df.dropna(subset=[target]).copy()
    if len(work) < 60:
        raise ValueError("Please provide at least 60 labeled rows for a meaningful train/test split.")

    X = work.drop(columns=[target])
    y_raw = work[target].astype(str)
    if y_raw.nunique() < 2:
        raise ValueError("The target must contain at least two classes/diseases.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train)
    Xtr = preprocessor.fit_transform(X_train)
    Xte = preprocessor.transform(X_test)

    lr = LogisticRegression(max_iter=1500, random_state=seed)
    rf = RandomForestClassifier(
        n_estimators=220, max_depth=None, class_weight="balanced", random_state=seed, n_jobs=2
    )
    xgb = _safe_xgb(len(class_names), seed)

    lr.fit(Xtr, y_train)
    rf.fit(Xtr, y_train)
    xgb.fit(Xtr, y_train)

    voting = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft",
        weights=[1, 1, 1],
    )
    voting.fit(Xtr, y_train)

    metrics = {
        "Logistic Regression": _metric_dict(y_test, lr.predict(Xte)),
        "Random Forest": _metric_dict(y_test, rf.predict(Xte)),
        "XGBoost": _metric_dict(y_test, xgb.predict(Xte)),
        "Voting Classifier": _metric_dict(y_test, voting.predict(Xte)),
    }

    quantum_model = None
    quantum_rows = 0
    if enable_quantum and qml is not None:
        try:
            quantum_model = train_quantum_kernel(Xtr, y_train, seed=seed, max_rows=min(250, len(Xtr)))
            q_pred, _ = quantum_predict(quantum_model, Xte)
            metrics["Quantum Kernel SVM"] = _metric_dict(y_test, q_pred)
            quantum_rows = len(quantum_model["train_states"])
        except Exception as exc:
            metrics["Quantum Kernel SVM"] = {"error": str(exc)}

    feature_min = {}
    feature_max = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            lo, hi = float(X[c].min()), float(X[c].max())
            if not np.isfinite(lo): lo = 0.0
            if not np.isfinite(hi): hi = lo + 1.0
            if lo == hi: hi = lo + 1.0
            feature_min[c] = lo
            feature_max[c] = hi

    return ModelBundle(
        target=target,
        feature_columns=X.columns.tolist(),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        preprocessor=preprocessor,
        label_encoder=label_encoder,
        logistic_regression=lr,
        random_forest=rf,
        xgboost=xgb,
        voting_classifier=voting,
        metrics=metrics,
        quantum_enabled=quantum_model is not None,
        quantum_model=quantum_model,
        feature_min=feature_min,
        feature_max=feature_max,
        training_rows=len(X_train),
        test_rows=len(X_test),
        quantum_rows=quantum_rows,
        random_state=seed,
    )


def predict_bundle(bundle: ModelBundle, row_df: pd.DataFrame) -> dict[str, Any]:
    x = row_df[bundle.feature_columns].copy()
    xt = bundle.preprocessor.transform(x)
    vc = bundle.voting_classifier
    pred_int = int(vc.predict(xt)[0])
    probs = vc.predict_proba(xt)[0]
    names = bundle.label_encoder.inverse_transform(np.arange(len(probs)))
    pred_name = bundle.label_encoder.inverse_transform([pred_int])[0]
    confidence = float(np.max(probs))

    if confidence >= 0.75:
        band = "High model confidence"
    elif confidence >= 0.50:
        band = "Moderate model confidence"
    else:
        band = "Low model confidence"

    result = {
        "prediction": pred_name,
        "confidence": confidence,
        "band": band,
        "probabilities": {str(k): float(v) for k, v in zip(names, probs)},
        "quantum": None,
    }
    if bundle.quantum_enabled and bundle.quantum_model is not None:
        try:
            q_pred, q_probs = quantum_predict(bundle.quantum_model, xt)
            q_name = bundle.label_encoder.inverse_transform(q_pred)[0]
            q_conf = float(np.max(q_probs[0]))
            result["quantum"] = {"prediction": q_name, "confidence": q_conf}
        except Exception as exc:
            result["quantum"] = {"error": str(exc)}
    return result


def shap_explanation(bundle: ModelBundle, row_df: pd.DataFrame) -> pd.DataFrame:
    if shap is None:
        raise ImportError("SHAP is not installed.")
    xt = bundle.preprocessor.transform(row_df[bundle.feature_columns])
    feature_names = bundle.preprocessor.get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(bundle.xgboost)
    explanation = explainer(xt)
    vals = np.asarray(explanation.values)
    pred_int = int(bundle.voting_classifier.predict(xt)[0])

    if vals.ndim == 3:
        values = vals[0, :, pred_int]
    elif vals.ndim == 2:
        values = vals[0]
    else:
        values = vals.reshape(-1)

    out = pd.DataFrame({"feature": feature_names, "shap_value": values})
    out["impact"] = out["shap_value"].abs()
    out["feature"] = out["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    out = out.sort_values("impact", ascending=False).head(12).reset_index(drop=True)
    return out


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(asdict(bundle), path)


def load_bundle(path: str | Path) -> ModelBundle:
    data = joblib.load(path)
    return ModelBundle(**data)
