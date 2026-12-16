import argparse, json
from pathlib import Path
from .agent import AnimalRecognitionAgent
from .config import Config

def main():
    parser = argparse.ArgumentParser(description="Animal Pattern Recognition Agent")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train"); train.add_argument("--data", default="data"); train.add_argument("--model", default="models/animal_agent.joblib"); train.add_argument("--classifier", default="linear_svm", choices=["dummy","knn","gaussian_nb","decision_tree","linear_svm","rbf_svm","logistic_regression","random_forest","transfer_svm"])
    pred = sub.add_parser("predict"); pred.add_argument("--model", default="models/animal_agent.joblib"); pred.add_argument("--image", required=True)
    args = parser.parse_args()
    if args.command == "train":
        agent = AnimalRecognitionAgent(Config(model_name=args.classifier)); agent.train(args.data); agent.save(args.model)
        print(json.dumps({"saved_model": args.model, "classes": agent.classes, "comparison": agent.training_summary}, indent=2))
    else:
        agent = AnimalRecognitionAgent(); agent.load(args.model); print(json.dumps(agent.predict(args.image), indent=2))
