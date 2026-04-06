from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC


Preprocessor = Optional[Callable[[str], str]]


def _prepare_texts(texts: Sequence[str], preprocessor: Preprocessor = None) -> List[str]:
    if preprocessor is None:
        return [str(text) for text in texts]
    return [preprocessor(str(text)) for text in texts]


def _compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba,
    class_names: Sequence[str],
) -> Dict:
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
    }

    try:
        encoder = LabelEncoder()
        encoder.fit(class_names)
        y_true_encoded = encoder.transform(y_true)
        if len(class_names) == 2:
            roc_auc = roc_auc_score(y_true_encoded, y_proba[:, 1])
        else:
            roc_auc = roc_auc_score(y_true_encoded, y_proba, multi_class="ovr", average="macro")
        metrics["roc_auc"] = round(float(roc_auc), 4)
    except Exception:
        metrics["roc_auc"] = "N/A"

    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        labels=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    return metrics


def train_and_evaluate_classifiers(
    texts: Sequence[str],
    labels: Sequence[str],
    preprocessor: Preprocessor = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Dict, Dict]:
    if len(texts) != len(labels):
        raise ValueError("Texts and labels must have the same length.")
    if len(texts) < 4:
        raise ValueError("Need at least 4 samples to train and evaluate classifiers.")

    label_values = [str(label) for label in labels]
    class_names = sorted(set(label_values))
    if len(class_names) < 2:
        raise ValueError("Need at least 2 classes for text classification.")

    processed_texts = _prepare_texts(texts, preprocessor)

    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts,
        label_values,
        test_size=test_size,
        random_state=random_state,
        stratify=label_values,
    )

    nb_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", MultinomialNB()),
        ]
    )
    nb_pipeline.fit(X_train, y_train)
    nb_pred = nb_pipeline.predict(X_test)
    nb_proba = nb_pipeline.predict_proba(X_test)
    nb_metrics = _compute_metrics(y_test, nb_pred, nb_proba, class_names)

    svm_base_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", SVC(probability=True, random_state=random_state)),
        ]
    )

    min_class_count = min(Counter(y_train).values())
    cv_folds = min(3, min_class_count)

    if cv_folds >= 2:
        grid = GridSearchCV(
            svm_base_pipeline,
            param_grid={
                "clf__C": [0.1, 1, 10],
                "clf__kernel": ["linear", "rbf"],
                "clf__gamma": ["scale", "auto"],
            },
            cv=cv_folds,
            scoring="f1_macro",
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        svm_model = grid.best_estimator_
        svm_meta = {
            "best_params": grid.best_params_,
            "best_cv_f1_macro": round(float(grid.best_score_), 4),
            "cv_folds": cv_folds,
        }
    else:
        # For tiny datasets where CV is invalid, train a default linear SVM.
        svm_model = Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", SVC(C=1, kernel="linear", probability=True, random_state=random_state)),
            ]
        )
        svm_model.fit(X_train, y_train)
        svm_meta = {
            "best_params": {"clf__C": 1, "clf__kernel": "linear"},
            "best_cv_f1_macro": "N/A",
            "cv_folds": cv_folds,
            "note": "Dataset too small for GridSearchCV; used default linear SVM.",
        }

    svm_pred = svm_model.predict(X_test)
    svm_proba = svm_model.predict_proba(X_test)
    svm_metrics = _compute_metrics(y_test, svm_pred, svm_proba, class_names)

    report = {
        "dataset": {
            "total_samples": len(processed_texts),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "classes": class_names,
        },
        "naive_bayes": nb_metrics,
        "svm": {**svm_metrics, **svm_meta},
    }

    models = {
        "naive_bayes": nb_pipeline,
        "svm": svm_model,
    }
    return report, models


def predict_text(
    text: str,
    models: Dict,
    model_name: str = "svm",
    preprocessor: Preprocessor = None,
) -> str:
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Available models: {list(models.keys())}")
    processed_text = _prepare_texts([text], preprocessor=preprocessor)[0]
    return str(models[model_name].predict([processed_text])[0])
