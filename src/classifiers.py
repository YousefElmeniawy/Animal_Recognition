from time import perf_counter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def build_model(name: str, random_state: int = 42):
    if name == "dummy": return DummyClassifier(strategy="most_frequent", random_state=random_state)
    if name == "knn": return Pipeline([("scaler", StandardScaler()), ("classifier", KNeighborsClassifier())])
    if name == "gaussian_nb": return GaussianNB()
    if name == "decision_tree": return DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=random_state)
    if name == "linear_svm": return Pipeline([("scaler", StandardScaler()), ("classifier", SVC(kernel="linear", probability=False, class_weight="balanced", random_state=random_state))])
    if name == "rbf_svm": return Pipeline([("scaler", StandardScaler()), ("classifier", SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=random_state))])
    if name == "logistic_regression": return Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state))])
    if name == "random_forest": return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=random_state, n_jobs=-1)
    raise ValueError(f"Unknown model: {name}")

def train_and_compare(X, y, random_state=42):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    specs = {
        "dummy": {}, "knn": {"classifier__n_neighbors": [3, 5, 7]},
        "gaussian_nb": {}, "decision_tree": {},
        "linear_svm": {"classifier__C": [0.1, 1, 10]},
        "rbf_svm": {"classifier__C": [1, 10], "classifier__gamma": ["scale", "auto"]},
        "logistic_regression": {"classifier__C": [0.1, 1, 10]}, "random_forest": {"max_depth": [None, 12]}
    }
    results, fitted = [], {}
    for name, grid in specs.items():
        model = build_model(name, random_state)
        started = perf_counter()
        if grid:
            search = GridSearchCV(model, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
            search.fit(X, y); model = search.best_estimator_; cv_score = search.best_score_
        else:
            scores = []
            for train_idx, val_idx in cv.split(X, y):
                fold_model = build_model(name, random_state); fold_model.fit(X[train_idx], y[train_idx])
                scores.append(accuracy_score(y[val_idx], fold_model.predict(X[val_idx])))
            model.fit(X, y); cv_score = sum(scores) / len(scores)
        elapsed = perf_counter() - started
        fitted[name] = model; results.append({"model": name, "cv_score": float(cv_score), "train_seconds": elapsed})
    return fitted, results
