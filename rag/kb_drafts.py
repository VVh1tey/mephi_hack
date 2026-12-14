import csv
import hashlib
import json
import re
from collections import defaultdict


def candidate_id(row):
    fields = (
        "conversation_id", "client_record", "agent_record", "action_type",
        "sub_intent", "symptom", "action_evidence", "response_evidence",
    )
    return hashlib.sha256(json.dumps([row[field] for field in fields]).encode()).hexdigest()[:20]


def collect_drafts(candidate_file, review_file, *, model):
    with candidate_file.open(encoding="utf-8-sig", newline="") as stream:
        candidates = {candidate_id(row): row for row in csv.DictReader(stream)}
    with review_file.open(encoding="utf-8") as stream:
        reviews = {
            entry["candidate_id"]: entry
            for line in stream if line.strip()
            if (entry := json.loads(line))["model"] == model
        }
    if not reviews:
        raise ValueError(f"No reviews for {model} in {review_file.name}.")

    groups = defaultdict(list)
    for key, review in reviews.items():
        row = candidates.get(key)
        if row is None:
            raise ValueError(f"Unknown candidate {key}; use the CSV from this Qwen run.")
        if (row["conversation_id"], row["source_file"], row["sub_intent"]) != (
            review["conversation_id"], review["source_file"], review["scenario"]
        ):
            raise ValueError(f"Mismatched provenance for candidate {key}.")
        words = re.findall(r"\w+", review["proposed_step"].casefold())
        if (
            review["verdict"] == "discard"
            or review["actor"] not in {"agent", "customer"}
            or int(row["agent_record"]) not in review["evidence_records"]
            or " ".join(words) in {"", "none", "n a", "unknown", "no step", "null"}
        ):
            continue
        group = (row["intent"], row["sub_intent"], row["action_type"], review["actor"])
        groups[group].append((review, row, " ".join(words)))

    drafts = []
    for key, items in sorted(groups.items()):
        intent, scenario, action, actor = key
        evidence = []
        signatures, dialogues = set(), set()
        ordered = sorted(items, key=lambda item: (
            item[0]["verdict"] != "supported", item[0]["outcome"] == "unknown",
            len(item[0]["proposed_step"]), item[0]["candidate_id"],
        ))
        for review, row, signature in ordered:
            if signature in signatures or row["conversation_id"] in dialogues:
                continue
            signatures.add(signature)
            dialogues.add(row["conversation_id"])
            evidence.append({
                "candidate_id": review["candidate_id"],
                "symptom": row["symptom"], "proposal": review["proposed_step"],
                "operator_excerpt": row["action_evidence"],
                "customer_response": row["response_evidence"],
                "reported_outcome": review["outcome"], "model_notes": review["reason"],
                "source_file": row["source_file"], "conversation_id": row["conversation_id"],
                "agent_record": int(row["agent_record"]),
                "evidence_records": review["evidence_records"],
            })
            if len(evidence) == 3:
                break
        drafts.append({
            "draft_id": "KB-DRAFT-" + hashlib.sha256("|".join(key).encode()).hexdigest()[:12].upper(),
            "status": "needs_review", "intent": intent, "sub_intent": scenario,
            "action_type": action, "actor": actor,
            "source_dialogue_count": len({row["conversation_id"] for _, row, _ in items}),
            "evidence": evidence,
        })
    return drafts, len(reviews), len(candidates)
