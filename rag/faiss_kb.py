"""Build and query the local Talkmap FAISS snapshot."""

import ast
import csv
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import faiss
import numpy as np

from hybrid import E5_MODEL, load_e5_encoder
from kb_drafts import candidate_id
from retrieve import RAG_DIR, terms


INDEX_FILE = RAG_DIR / ".output" / "telecom_faiss.zip"
MODEL_ID = "mephi-qwen4-iq3-xxs"
EVIDENCE_PATTERN = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\w)(?:\+\d{1,3}[\s.-]?)?"
    r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)|\b\d{5,}\b",
)


def redact(text):
    return EVIDENCE_PATTERN.sub("[redacted]", text)


def article_record(article):
    source = article["source"]
    return {
        "id": article["article_id"], "kind": "article", "title": article["title"],
        "intent": article["intent"], "sub_intent": article["sub_intent"],
        "search_text": " ".join([
            article["title"], *article["symptoms"], *article["aliases"], *article["devices"],
        ]),
        "devices": article["devices"], "steps": article["steps"],
        "source_file": source["file"], "conversation_id": source["conversation_id"],
    }


def load_records(output, model=MODEL_ID):
    with (output / "review_candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
        candidates = {candidate_id(row): row for row in csv.DictReader(stream)}
    with (output / "qwen_review.jsonl").open(encoding="utf-8") as stream:
        reviews = {
            entry["candidate_id"]: entry
            for line in stream if line.strip()
            if (entry := json.loads(line))["model"] == model
        }
    if not candidates or candidates.keys() != reviews.keys():
        raise ValueError(f"Candidate/review mismatch: {len(candidates.keys() - reviews.keys())} missing, "
                         f"{len(reviews.keys() - candidates.keys())} unknown.")
    records = []
    for key, row in candidates.items():
        review = reviews[key]
        if (row["conversation_id"], row["source_file"], row["sub_intent"]) != (
            review["conversation_id"], review["source_file"], review["scenario"]
        ):
            raise ValueError(f"Mismatched evidence for candidate {key}.")
        symptom = redact(row["symptom"])
        operator_excerpt = redact(row["action_evidence"])
        records.append({
            "id": key, "kind": "evidence", "intent": row["intent"], "sub_intent": row["sub_intent"],
            "search_text": " ".join((symptom, operator_excerpt)),
            "symptom": symptom, "operator_excerpt": operator_excerpt,
            "action_type": row["action_type"], "actor": review["actor"],
            "proposal": redact(review["proposed_step"]), "verdict": review["verdict"],
            "outcome": review["outcome"], "source_file": row["source_file"],
            "conversation_id": row["conversation_id"], "agent_record": int(row["agent_record"]),
            "evidence_records": review["evidence_records"],
        })
    with (output / "kb_seed.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            records.append(article_record(json.loads(line)))
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Duplicate record IDs in the FAISS snapshot.")
    return records


def build_index(records, encoder):
    if not records:
        raise ValueError("The snapshot has no records.")
    passages = [f"passage: {record['search_text']}" for record in records]
    vectors = np.ascontiguousarray(list(encoder.embed(passages, batch_size=32)), dtype=np.float32)
    if vectors.shape != (len(records), 384) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid E5 embedding matrix: {vectors.shape}.")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_snapshot(path, records, index):
    if index.ntotal != len(records):
        raise ValueError("FAISS index and document count differ.")
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as file:
        temporary = Path(file.name)
    try:
        with ZipFile(temporary, "w") as archive:
            archive.writestr("index.faiss", faiss.serialize_index(index).tobytes())
            archive.writestr("documents.jsonl", "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ))
            archive.writestr("manifest.json", json.dumps({
                "version": 1, "encoder": E5_MODEL, "dimensions": index.d, "count": index.ntotal,
            }))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_demo_kb():
    faiss.omp_set_num_threads(1)
    if INDEX_FILE.is_file():
        return FaissKB()

    notebook = json.loads((RAG_DIR / "build_knowledge_base.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "".join(cell["source"]).startswith("REVIEWED_ARTICLES ="))
    articles = ast.literal_eval(ast.parse(source).body[0].value)
    records = [article_record(article) for article in articles]
    encoder = load_e5_encoder()
    index = build_index(records, encoder)
    snapshot = INDEX_FILE.with_name("demo_articles.zip")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    save_snapshot(snapshot, records, index)
    return FaissKB(snapshot, encoder=encoder)


class FaissKB:
    def __init__(self, path=INDEX_FILE, *, encoder=None):
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.records = [json.loads(line) for line in archive.read("documents.jsonl").splitlines()]
            self.index = faiss.deserialize_index(np.frombuffer(archive.read("index.faiss"), dtype=np.uint8))
        if (
            manifest != {"version": 1, "encoder": E5_MODEL, "dimensions": 384, "count": len(self.records)}
            or self.index.ntotal != len(self.records) or self.index.d != 384
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            raise ValueError("Invalid FAISS snapshot. Rebuild it with build_faiss.ipynb.")
        self.encoder = encoder if encoder is not None else load_e5_encoder()
        self.articles = {item["id"]: item for item in self.records if item["kind"] == "article"}

    def search(self, message, *, intent=None, device="", limit=5):
        result = {"status": "needs_context", "intent": intent, "articles": [], "draft": None, "evidence": []}
        if len(terms(message)) < 2:
            return result
        vector = np.ascontiguousarray(
            list(self.encoder.embed([f"query: {redact(message)} {device}".strip()])), dtype=np.float32,
        )
        faiss.normalize_L2(vector)
        scores, positions = self.index.search(vector, self.index.ntotal)
        for score, position in zip(scores[0], positions[0], strict=True):
            entry = self.records[int(position)]
            if entry["kind"] == "article" and len(result["articles"]) < limit:
                result["articles"].append({**entry, "article_id": entry["id"], "score": float(score)})
            elif entry["kind"] == "evidence" and len(result["evidence"]) < limit and entry["verdict"] != "discard":
                result["evidence"].append({**entry, "score": float(score)})
            if len(result["articles"]) == len(result["evidence"]) == limit:
                break
        result["status"] = "review_article" if result["articles"] else "no_article"
        result["stages"] = {"faiss": result["articles"]}
        return result

    def steps(self, article_id):
        return [
            {"next_on_failure": None, "reference_url": None, **step}
            for step in self.articles[article_id]["steps"]
        ]
