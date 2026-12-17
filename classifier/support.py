import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA = Path(__file__).parent / "support_data"
SEED = 42


def read_jsonl(path):
    with (DATA / path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


schema = json.loads((DATA / "support_schema.json").read_text(encoding="utf-8"))
routes, articles = schema["routes"], schema["articles"]
special = {"other", "needs_context"}
leaves = sorted([*articles, *special])
axes = {
    "leaf": leaves,
    "sentiment": ["negative", "neutral", "positive"],
    "urgency": ["high", "routine"],
}

train = read_jsonl("weak_train.jsonl")


def document(row):
    return " [SEP] ".join([row["text"], *reversed(row["history"][-2:])])


words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
matrix = words.fit_transform([document(r) for r in train])
linear = {}
for field in axes:
    linear[field] = LogisticRegression(
        C=4, class_weight="balanced", max_iter=400, random_state=SEED
    ).fit(matrix, [r[field] for r in train])


def word_predictions(rows):
    x = words.transform([document(r) for r in rows])
    subtype = linear["leaf"]
    probabilities = subtype.predict_proba(x)
    predictions = []
    for p, urgency, sentiment in zip(
        probabilities, linear["urgency"].predict(x), linear["sentiment"].predict(x), strict=True
    ):
        scores = {
            str(label): float(value) for label, value in zip(subtype.classes_, p, strict=True)
        }
        leaf = max(scores, key=scores.get)
        parent = leaf.split("/")[0]
        mass = sum(v for k, v in scores.items() if k.split("/")[0] == parent)
        predictions.append(
            dict(
                leaf=leaf,
                intent=parent,
                score=mass,
                leaf_scores=scores,
                urgency=str(urgency),
                sentiment=str(sentiment),
            )
        )
    return predictions
