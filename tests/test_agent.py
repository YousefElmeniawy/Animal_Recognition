import numpy as np
from PIL import Image
from src.agent import AnimalRecognitionAgent
from src.config import Config

def test_agent_prediction_contract(tmp_path):
    # Tiny synthetic dataset used only to test the API contract.
    for split in ["train"]:
        for label, color in [("cat", (220, 30, 30)), ("dog", (30, 30, 220))]:
            folder = tmp_path / split / label; folder.mkdir(parents=True)
            for i in range(4): Image.new("RGB", (32, 32), color).save(folder / f"{i}.png")
    agent = AnimalRecognitionAgent(Config(model_name="linear_svm")); agent.train(str(tmp_path), evaluate=False)
    image = tmp_path / "query.png"; Image.new("RGB", (32, 32), (220, 30, 30)).save(image)
    result = agent.predict(str(image))
    assert {"predicted_class", "confidence", "top_k_predictions", "decision_status", "explanation"} <= result.keys()
    assert 0 <= result["confidence"] <= 1
