"""Retrieve reviewed Talkmap articles from Neo4j and prepare a sourced draft."""

import argparse
import ast
from base64 import b64encode
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


RAG_DIR = Path(__file__).resolve().parent
TOPIC_NOTEBOOK = RAG_DIR.parent / "intent_labeling" / "telecom_intent_labeling.ipynb"
INDEX_NAME = "mephi_rag_articles"
SEARCH_QUERY = """
CALL db.index.fulltext.queryNodes('mephi_rag_articles', $query) YIELD node, score
MATCH (node)-[:HAS_INTENT]->(intent:KbIntent)
MATCH (node)-[:DERIVED_FROM]->(source:KbDialogue)
OPTIONAL MATCH (node)-[:APPLIES_TO]->(device:KbDevice)
WITH node, intent, source, score, collect(DISTINCT device.name) AS devices
WITH node, intent, source, score, devices,
     score * CASE WHEN intent.name = $intent THEN 1.15 ELSE 1.0 END AS rank
ORDER BY rank DESC, node.id
LIMIT 5
RETURN node.id AS article_id, node.name AS title, node.sub_intent AS sub_intent,
       intent.name AS intent, devices, score, rank, node.search_text AS search_text,
       source.id AS conversation_id, source.file AS source_file
"""
STEP_QUERY = """
MATCH (:KbArticle {id: $article_id})-[:HAS_STEP]->(step:KbStep)
OPTIONAL MATCH (step)-[:NEXT_ON_FAILURE]->(following:KbStep)
RETURN step.id AS step_id, step.position AS position, step.actor AS actor,
       step.conditions AS conditions, step.instruction AS instruction,
       step.source_turns AS source_turns, step.reference_url AS reference_url,
       following.id AS next_on_failure
ORDER BY position, step_id
"""
STOPWORDS = set("""
a about am an and are as at be been but by can could did do does for from had
has have hello hey hi how i i'm in is it its me my of on or please should so
still that the them then there they this to up use was we what when where why
will with would you your problem issue help trying working work help need
""".split())
SERVICE_LABELS = {"other", "needs_context"}


def load_topic_map(path=TOPIC_NOTEBOOK):
    """Read the team's literal mapping without running its BERTopic notebook."""
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", ()))
        if cell.get("cell_type") != "code" or not re.search(r"(?m)^\s*cluster_to_intent\s*=", source):
            continue
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "cluster_to_intent"
                for target in statement.targets
            ):
                mapping = ast.literal_eval(statement.value)
                if isinstance(mapping, dict) and mapping and all(
                    isinstance(topic, int) and isinstance(intent, str)
                    for topic, intent in mapping.items()
                ):
                    return mapping
    raise ValueError(f"Cannot find a literal cluster_to_intent mapping in {path.name}.")


class Neo4jQuery:
    def __init__(self):
        password = os.environ.get("NEO4J_PASSWORD")
        password_path = RAG_DIR / ".output" / "neo4j-password.txt"
        if password is None and password_path.is_file():
            password = password_path.read_text(encoding="utf-8-sig").strip()
        if not password:
            raise RuntimeError("Set NEO4J_PASSWORD or provide rag/.output/neo4j-password.txt.")
        token = b64encode(f"neo4j:{password}".encode()).decode()
        self.headers = {"Authorization": f"Basic {token}", "Content-Type": "application/json"}

    def __call__(self, statement, **parameters):
        request = Request(
            "http://127.0.0.1:7474/db/neo4j/query/v2",
            data=json.dumps({"statement": statement, "parameters": parameters}).encode(),
            headers=self.headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=30) as response:
                body = json.load(response)
        except HTTPError as error:
            body = json.load(error)
            details = body.get("errors", ())
            message = "; ".join(detail.get("message", "") for detail in details)
            raise RuntimeError(f"Neo4j HTTP {error.code}: {message or error.reason}") from error
        except URLError as error:
            raise RuntimeError(f"Neo4j is unavailable on localhost:7474: {error.reason}") from error
        if body.get("errors"):
            raise RuntimeError("; ".join(error["message"] for error in body["errors"]))
        data = body.get("data") or {}
        return [dict(zip(data.get("fields", ()), row)) for row in data.get("values", ())]


def prepare_index(query):
    query("""
        CREATE FULLTEXT INDEX mephi_rag_articles IF NOT EXISTS
        FOR (article:KbArticle) ON EACH [article.name, article.search_text]
    """)
    query("CALL db.awaitIndex($index, 20)", index=INDEX_NAME)


def terms(text):
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))
    return list(dict.fromkeys(word for word in words if len(word) > 1 and word not in STOPWORDS))


def choose_next_step(steps, failed_steps):
    if not steps:
        return None
    current = steps[0]
    by_id = {step["step_id"]: step for step in steps}
    visited = set()
    while current and current["step_id"] in failed_steps:
        if current["step_id"] in visited:
            return None
        visited.add(current["step_id"])
        current = by_id.get(current["next_on_failure"])
    return current


def retrieve(query, message, *, previous="", intent=None, device="",
             article_id=None, failed_steps=(), confirmed_steps=()):
    result = lexical_search(query, message, previous=previous, intent=intent, device=device)
    if article_id is not None and result["articles"]:
        return prepare_draft(query, result, article_id, failed_steps, confirmed_steps)
    return result


def lexical_search(query, message, *, previous="", intent=None, device=""):
    current_terms = terms(message)
    if not current_terms or len(current_terms) < 3:
        current_terms = list(dict.fromkeys([*current_terms, *terms(previous)]))
    search_terms = list(dict.fromkeys([*current_terms, *terms(device)]))[:32]
    if len(current_terms) < 2:
        return {"intent": intent, "status": "needs_context", "articles": [], "draft": None}
    lucene = " OR ".join(f'"{term}"' for term in search_terms)
    articles = query(SEARCH_QUERY, query=lucene, intent=intent if intent not in SERVICE_LABELS else None)
    result = {"intent": intent, "status": "no_article", "articles": articles, "draft": None}
    if not articles:
        return result
    result["status"] = "review_article"
    return result


def prepare_draft(query, result, article_id, failed_steps=(), confirmed_steps=()):
    return draft_from_steps(
        result, article_id, query(STEP_QUERY, article_id=article_id), failed_steps, confirmed_steps,
    )


def draft_from_steps(result, article_id, steps, failed_steps=(), confirmed_steps=()):
    articles = result["articles"]
    article = next((article for article in articles if article["article_id"] == article_id), None)
    if article is None:
        raise ValueError(f"Selected article {article_id} is not in the retrieved results.")
    step = choose_next_step(steps, failed_steps)
    result["status"] = "no_next_step"
    if step is None:
        return result
    result["selected_step"] = step
    if step["conditions"] and step["step_id"] not in confirmed_steps:
        result["status"] = "confirm_conditions"
        return result
    result["status"] = "draft"
    result["draft"] = {
        "text": step["instruction"],
        "actor": step["actor"],
        "article_id": article_id,
        "step_id": step["step_id"],
        "source_file": article["source_file"],
        "conversation_id": article["conversation_id"],
        "source_turns": step["source_turns"],
        "reference_url": step["reference_url"],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?")
    parser.add_argument("--previous", default="", help="Previous customer message if needed.")
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--intent", help="Intent predicted from the available prefix.")
    routing.add_argument("--topic-id", type=int, help="Precomputed team BERTopic ID.")
    parser.add_argument("--device", default="", help="Device extracted from the available prefix.")
    parser.add_argument("--article", help="Article selected by the agent from the results.")
    parser.add_argument("--failed-step", action="append", default=[])
    parser.add_argument("--confirmed-step", action="append", default=[])
    parser.add_argument("--prepare", action="store_true", help="Create the full-text index.")
    args = parser.parse_args()
    if not args.prepare and not args.message:
        parser.error("Provide a message or use --prepare.")
    try:
        mapping = load_topic_map()
        intent = args.intent
        if args.topic_id is not None:
            if args.topic_id not in mapping:
                parser.error(f"Unknown team topic ID: {args.topic_id}.")
            intent = mapping[args.topic_id]
        if intent is not None and intent not in set(mapping.values()):
            parser.error(f"Unknown team intent: {intent}.")
        query = Neo4jQuery()
        if args.prepare:
            prepare_index(query)
        if args.message:
            result = retrieve(
                query, args.message, previous=args.previous, intent=intent, device=args.device,
                article_id=args.article, failed_steps=args.failed_step,
                confirmed_steps=args.confirmed_step,
            )
            result["topic_id"] = args.topic_id
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
