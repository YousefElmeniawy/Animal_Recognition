from pathlib import Path
import joblib
import numpy as np
from .config import Config
from .data_loader import load_image, load_split
from .feature_extraction import extract_features
from .classifiers import build_model, train_and_compare
from .evaluation import evaluate_model
from .preprocessing import augment_training
from .data_loader import discover_dataset
from .transfer_learning import ResNet18Embedder

class AnimalRecognitionAgent:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.model = None; self.classes: list[str] = []; self.feature_dim = None; self.training_summary = []
        self.embedder = None

    def train(self, data_dir: str, evaluate: bool = True) -> None:
        if self.config.model_name == "transfer_svm":
            self._train_transfer(data_dir, evaluate)
            return
        images, y, self.classes, _ = load_split(data_dir, "train", self.config.image_size)
        images, y = augment_training(images, y, enabled=True)
        X = extract_features(images, self.config.feature_mode, self.config.color_bins)
        self.feature_dim = X.shape[1]
        fitted, self.training_summary = train_and_compare(X, y, self.config.random_state)
        if self.config.model_name not in fitted: raise ValueError(f"Model not trained: {self.config.model_name}")
        self.model = fitted[self.config.model_name]
        if evaluate and (Path(data_dir) / "test").is_dir():
            test_images, test_y, test_classes, _ = load_split(data_dir, "test", self.config.image_size)
            if test_classes != self.classes: raise ValueError("Train/test class directories do not match")
            test_X = extract_features(test_images, self.config.feature_mode, self.config.color_bins)
            evaluate_model(self.model, test_X, test_y, self.classes)

    def _train_transfer(self, data_dir: str, evaluate: bool = True) -> None:
        train_paths, y, self.classes = discover_dataset(data_dir, "train")
        self.embedder = ResNet18Embedder()
        X = self.embedder.transform_paths(train_paths)
        self.feature_dim = X.shape[1]
        self.model = build_model("linear_svm", self.config.random_state)
        self.model.fit(X, y)
        self.training_summary = [{"model": "transfer_svm_resnet18", "cv_score": None, "train_seconds": None}]
        if evaluate and (Path(data_dir) / "test").is_dir():
            test_paths, test_y, test_classes = discover_dataset(data_dir, "test")
            if test_classes != self.classes: raise ValueError("Train/test class directories do not match")
            test_X = self.embedder.transform_paths(test_paths)
            evaluate_model(self.model, test_X, test_y, self.classes)

    def predict(self, image_path: str, top_k: int | None = None) -> dict:
        if self.model is None: raise RuntimeError("Agent is not trained or loaded")
        image = load_image(image_path, self.config.image_size)
        if self.config.model_name == "transfer_svm":
            if self.embedder is None: self.embedder = ResNet18Embedder()
            temporary = Path(image_path)
            X = self.embedder.transform_paths([temporary])
        else:
            X = extract_features(np.expand_dims(image, 0), self.config.feature_mode, self.config.color_bins)
        predicted_index = int(self.model.predict(X)[0])
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(X)).reshape(-1)
            if len(self.classes) == 2 and scores.size == 1:
                scores = np.array([-scores[0], scores[0]])
            scores = scores - np.max(scores)
            probabilities = np.exp(scores) / np.exp(scores).sum()
        else:
            probabilities = self.model.predict_proba(X)[0]
        order = np.argsort(probabilities)[::-1]
        k = min(top_k or self.config.top_k, len(self.classes))
        top = [{"class": self.classes[i], "probability": round(float(probabilities[i]), 6)} for i in order[:k]]
        confidence = float(probabilities[predicted_index])
        status = "accepted" if confidence >= self.config.confidence_threshold else "uncertain"
        return {"predicted_class": self.classes[predicted_index], "confidence": round(confidence, 6), "top_k_predictions": top, "decision_status": status, "explanation": "The class is selected by the classifier decision function; confidence is a score-derived estimate and may not be calibrated."}

    def save(self, model_path: str) -> None:
        if self.model is None: raise RuntimeError("Cannot save an untrained agent")
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "classes": self.classes, "config": self.config.to_dict(), "feature_dim": self.feature_dim, "training_summary": self.training_summary}, model_path)

    def load(self, model_path: str) -> None:
        bundle = joblib.load(model_path)
        self.model = bundle["model"]; self.classes = bundle["classes"]; self.config = Config.from_dict(bundle["config"]); self.feature_dim = bundle["feature_dim"]; self.training_summary = bundle.get("training_summary", [])
