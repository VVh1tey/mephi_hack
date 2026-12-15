"""Use the team's BERTopic taxonomy to route an in-progress support dialogue."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .retrieve import (
        TOPIC_NOTEBOOK, draft_from_steps, lexical_search, load_topic_map, prepare_draft, terms,
    )
else:
    from retrieve import (
        TOPIC_NOTEBOOK, draft_from_steps, lexical_search, load_topic_map, prepare_draft, terms,
    )

    project = str(Path(__file__).resolve().parents[1])
    if project not in sys.path:
        sys.path.insert(0, project)

from ner import NAMES, extract_entities
from classifier.support import routes, word_predictions


ROUTING_RULES = [
    (2, r"\b(?:cancel|terminate|disconnect)\b.{0,45}\b(?:service|line|contract|plan)\b"),
    (14, r"\b(?:e[ -]?sim|sim card)\b"),
    (36, r"\b(?:hotspot|tethering)\b.{0,35}\b(?:plan|allowance|limit|upgrade)\b"),
    (0, r"\b(?:roaming|abroad|overseas|international trip|international data)\b"),
    (13, r"\b(?:hot[ -]?spot|tethering)\b"),
    (6, r"\b(?:log[ -]?in|sign[ -]?in|password reset|reset.{0,12}password)\b"),
    (9, r"\b(?:charged twice|double charge|refund|bill(?:ing)?|payment)\b"),
    (63, r"\b(?:dropped calls?|calls?\s+(?:keep\s+)?(?:dropping|disconnecting|cutting out))\b"),
    (198, r"\b(?:mobile data|cellular data|mobile internet)\b"),
]
ROUTING_RULES = [(topic, re.compile(pattern, re.I)) for topic, pattern in ROUTING_RULES]
DEVICES = re.compile(
    r"\b(?:Samsung\s+)?Galaxy\s+[A-Z]\d{1,3}(?:\s+(?:Ultra|Plus|FE))?"
    r"|\biPhone\s+\d{1,2}(?:\s+(?:Pro Max|Pro|Plus|Mini))?"
    r"|\b(?:Google\s+)?Pixel\s+\d{1,2}(?:\s+(?:Pro|XL))?", re.I,
)
OS = re.compile(r"\b(?:iOS|Android)\s+\d{1,2}(?:\.\d{1,2}){0,2}\b", re.I)
HOTSPOT_TOGGLED = re.compile(
    r"\b(?:already toggled|turned (?:it|the hotspot) off and (?:back )?on|"
    r"toggled (?:it|the hotspot)|switched (?:it|the hotspot) off and (?:back )?on)\b", re.I,
)
STILL_FAILS = re.compile(r"\b(?:still|didn['’]t help|didn['’]t work|no luck)\b", re.I)
CARD_TOPICS = {
    "KB-HOTSPOT-S21": 13, "KB-ROAMING-DATA": 0, "KB-ROAMING-NO-SERVICE": 0, "KB-ESIM-QR": 14,
    "KB-ACCOUNT-RESET": 6, "KB-ACCOUNT-RECOVERY-ESCALATE": 6, "KB-CANCEL-VERIFY": 2,
    "KB-CALL-DROPS": 63, "KB-CALLS-AFTER-OUTAGE": 63, "KB-DATA-DISABLED": 198,
}
RESET_ATTEMPTED = re.compile(
    r"\b(?:already (?:tried )?reset(?:ting)?|reset my password|after (?:a |the )?password reset)\b", re.I,
)


def matches_context(article_id, topic_id, history):
    if CARD_TOPICS.get(article_id, topic_id) != topic_id:
        return False
    outage = bool(re.search(r"\b(?:outage|network restoration)\b", history, re.I))
    reset_failed = bool(RESET_ATTEMPTED.search(history) and STILL_FAILS.search(history))
    before_call = bool(re.search(r"\b(?:calls?|voice|can't call|no service|no signal)\b", history, re.I))
    distinctions = {
        "KB-CANCEL-VERIFY": bool(re.search(r"\b(?:mobile|cellular|phone|wireless)\s+(?:service|line|plan|contract)\b", history, re.I)),
        "KB-CALL-DROPS": not outage,
        "KB-CALLS-AFTER-OUTAGE": outage,
        "KB-ACCOUNT-RESET": not reset_failed,
        "KB-ACCOUNT-RECOVERY-ESCALATE": reset_failed,
        "KB-ROAMING-DATA": not before_call,
        "KB-ROAMING-NO-SERVICE": before_call,
    }
    return distinctions.get(article_id, True)


class TeamIntents:
    def __init__(self, classifier=None):
        self.classifier = classifier
        self.mapping = load_topic_map()
        notebook = json.loads(TOPIC_NOTEBOOK.read_text(encoding="utf-8-sig"))
        self.subthemes = {}
        self.examples = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            blocks = re.split(r"(?m)^### T(\d+)\b", "".join(cell["source"]))
            for number, content in zip(blocks[1::2], blocks[2::2], strict=True):
                topic = int(number)
                self.examples[topic] = set(terms(content))
                explicit = re.search(r"\bsub:\s*([a-z0-9_]+(?:,\s*[a-z0-9_]+)*)", content)
                if explicit and "," not in explicit[1]:
                    self.subthemes[topic] = explicit[1]
        self.frequency = Counter(word for words in self.examples.values() for word in words)

    def predict(self, current, previous):
        for text in (current, previous):
            for topic, rule in ROUTING_RULES:
                if rule.search(text):
                    return self.result(topic)
        words = set(terms(current)) | set(terms(previous))
        scores = []
        for topic, keywords in self.examples.items():
            if self.mapping.get(topic) in {None, "other", "needs_context"}:
                continue
            overlap = words & keywords
            if len(overlap) >= 2:
                score = sum(1 / self.frequency[word] for word in overlap)
                scores.append((score, -topic))
        if scores:
            return self.result(-max(scores)[1])
        return {
            "intent": "other" if len(words) >= 3 else "needs_context",
            "sub_intent": None, "topic_id": None,
        }

    def result(self, topic):
        return {
            "intent": self.mapping[topic], "sub_intent": self.subthemes.get(topic),
            "topic_id": topic,
        }


def analyze_turn(messages, team, query=None, hybrid=None, *, faiss_kb=None):
    current = messages[-1]
    previous = " ".join(messages[-3:-1])
    route = team.predict(current, previous)
    history = f"{current} {previous}".strip()
    if route["topic_id"] is not None and team.predict(current, "")["topic_id"] == route["topic_id"]:
        prior_route = team.predict(previous, "")
        if prior_route["topic_id"] is not None and prior_route["intent"] != route["intent"]:
            history = current
    attributes = word_predictions([{"text": current, "history": messages[:-1]}])[0]
    if team.classifier is not None:
        intent = team.classifier.predict(" ".join(messages[-2:]))
        if intent != route["intent"]:
            route = {"intent": intent, "sub_intent": None, "topic_id": None}
    route["queue"] = routes[route["intent"]]
    route["sentiment"] = attributes["sentiment"]
    route["urgency"] = attributes["urgency"]
    if not route["sub_intent"] and attributes["leaf"].startswith(route["intent"] + "/"):
        route["sub_intent"] = attributes["leaf"].split("/", 1)[1]
    device = DEVICES.search(history)
    os_version = OS.search(history)
    spans = extract_entities(current)
    mentions = {}
    for span in spans:
        values = mentions.setdefault(NAMES[span["label"]], [])
        if span["text"] not in values:
            values.append(span["text"])
    entities = {label: ", ".join(values) for label, values in mentions.items()}
    for label, match in (("Устройство", device), ("ОС", os_version)):
        if match and label not in entities:
            entities[label] = match[0]
    if route["topic_id"] is None:
        clarify = route["intent"] != "other"
        return {
            "route": route, "entities": entities, "entity_spans": spans,
            "pipeline": {"articles": [], "status": "needs_context" if clarify else "no_article"},
            "answer": "Could you tell me what you need help with?" if clarify
                      else "Передайте обращение оператору для проверки.",
        }
    hints = {"intent": route["intent"], "device": device[0] if device else ""}
    if faiss_kb is not None:
        pipeline = faiss_kb.search(history, **hints)
    elif hybrid:
        pipeline = hybrid.search(query, history, **hints)
    else:
        pipeline = lexical_search(query, history, **hints)
        pipeline["stages"] = {"lexical": pipeline["articles"]}

    answer = "В базе пока нет подтверждённой инструкции для этого запроса."
    matching = [row for row in pipeline["articles"] if row["intent"] == route["intent"]]
    article = next((
        row for row in matching
        if matches_context(row["article_id"], route["topic_id"], history)
    ), None)
    if not article:
        pipeline["status"] = "no_article"
    else:
        article_id = article["article_id"]
        failed = []
        confirmed = []
        if article_id == "KB-HOTSPOT-S21":
            toggled = HOTSPOT_TOGGLED.search(history)
            if re.search(r"\b(?:turned on|enabled|already on)\b", history, re.I):
                confirmed.append("toggle_hotspot")
            if toggled and STILL_FAILS.search(history):
                failed.append("toggle_hotspot")
                if device and "galaxy" in device[0].lower():
                    confirmed.append("check_software_update")
        elif article_id == "KB-ROAMING-DATA" and re.search(
            r"\b(?:carrier confirmed|roaming (?:is )?included|my plan includes roaming)\b", history, re.I,
        ):
            confirmed.append("check_data_roaming")
        elif article_id == "KB-ESIM-QR" and (
            re.search(r"\b(?:supports? esim|esim compatible)\b", history, re.I)
            and re.search(r"\b(?:received|got|sent|provided)\b.{0,50}\bqr code\b", history, re.I)
        ):
            confirmed.append("scan_carrier_qr")
        elif article_id == "KB-CANCEL-VERIFY" and re.search(
            r"\b(?:want|need|calling|asked)\s+to\s+(?:cancel|terminate)\b", history, re.I,
        ):
            confirmed.append("verify_account_holder")
        elif article_id == "KB-CALLS-AFTER-OUTAGE" and re.search(
            r"\b(?:carrier confirmed|operator confirmed|provider confirmed)\b.{0,55}\b(?:restored|resolved|fixed)\b", history, re.I,
        ):
            confirmed.append("restart_after_restoration")
        if faiss_kb is not None:
            pipeline = draft_from_steps(pipeline, article_id, faiss_kb.steps(article_id), failed, confirmed)
        else:
            pipeline = prepare_draft(query, pipeline, article_id, failed, confirmed)
        if pipeline["draft"]:
            answer = pipeline["draft"]["text"]
        elif pipeline["status"] == "confirm_conditions":
            prompts = {
                "toggle_hotspot": (
                    "Can you turn Mobile Hotspot on in Settings?" if device
                    else "What phone are you using, and can you turn Mobile Hotspot on in Settings?"
                ),
                "check_software_update": "Which Samsung Galaxy model are you using?",
                "check_data_roaming": "Does your carrier confirm roaming coverage and charges for your destination?",
                "scan_carrier_qr": "Does your phone support eSIM, and has your carrier sent you an activation QR code?",
                "verify_account_holder": "Would you like to cancel the mobile service on this line?",
                "reconnect_roaming_network": "Can you briefly disconnect the phone from the cellular network to try reconnecting?",
                "restart_after_restoration": "Has your carrier confirmed that the local outage is resolved?",
                "review_failed_reset": "Confirm the account holder through the carrier's verification workflow before reviewing the failed reset.",
                "use_official_password_reset": "Are you using the carrier's official app, and have you already used its Forgot Password option?",
                "cycle_airplane_mode": "Are you off the call and able to disconnect from the cellular network briefly?",
                "turn_off_airplane_mode": "Is Airplane Mode currently on, and can you switch it off?",
            }
            answer = prompts.get(pipeline["selected_step"]["step_id"], "Уточните применимость шага перед ответом.")
    return {
        "route": route, "entities": entities, "entity_spans": spans,
        "pipeline": pipeline, "answer": answer,
    }
