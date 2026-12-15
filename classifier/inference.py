from pathlib import Path

import joblib
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CACHE_DIR = Path(__file__).parent / "cache"


def load_demo_classifier():
    if not CACHE_DIR.exists():
        return None
    files = ["label_encoder.pkl", "best_distilbert/config.json",
             "best_distilbert/model.safetensors", "best_distilbert/tokenizer.json"]
    missing = [name for name in files if not (CACHE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Дополните classifier/cache: " + ", ".join(missing))
    return load_classifier()


class TopicClassifier:
    def __init__(self, model, model_type: str, label_encoder, device: str = None, tokenizer=None):
        self.model = model
        self.model_type = model_type
        self.label_encoder = label_encoder
        self.tokenizer = tokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if model_type == "distilbert":
            if self.tokenizer is None:
                raise ValueError("Для distilbert нужен tokenizer")
            self.model.to(self.device)
            self.model.eval()
        elif model_type != "linear_svc":
            raise ValueError(f"Unknown model_type: {model_type}")

    def predict(self, text: str) -> str:
        if self.model_type == "linear_svc":
            X = pd.DataFrame({"full_text": [text]})
            pred = self.model.predict(X)[0]
            return pred if isinstance(pred, str) else self.label_encoder.inverse_transform([pred])[0]

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=64,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        pred = int(torch.argmax(logits, dim=-1).item())
        return self.label_encoder.inverse_transform([pred])[0]


def load_classifier(model_type="distilbert"):
    label_encoder = joblib.load(CACHE_DIR / "label_encoder.pkl")
    if model_type == "linear_svc":
        model = joblib.load(CACHE_DIR / "best_baseline_model.pkl")
        return TopicClassifier(model, model_type, label_encoder)

    if model_type != "distilbert":
        raise ValueError(f"Unknown model_type: {model_type}")

    torch.set_num_threads(1)
    bert_dir = CACHE_DIR / "best_distilbert"
    model = AutoModelForSequenceClassification.from_pretrained(bert_dir)
    tokenizer = AutoTokenizer.from_pretrained(bert_dir)
    return TopicClassifier(model, model_type, label_encoder, tokenizer=tokenizer)
