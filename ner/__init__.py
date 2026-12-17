import gzip
import json
import re
from functools import lru_cache
from pathlib import Path

TYPES = ("DEVICE", "SERVICE", "PERIOD", "OS", "PLAN", "ERROR_MESSAGE", "CONNECTION",
         "AMOUNT", "PAYMENT_METHOD", "PROBLEM")
NAMES = {"DEVICE": "Устройство", "SERVICE": "Услуга", "PERIOD": "Период проблемы", "OS": "ОС",
         "PLAN": "Тариф", "ERROR_MESSAGE": "Сообщение об ошибке",
         "CONNECTION": "Тип подключения", "PROBLEM": "Проблема",
         "AMOUNT": "Сумма", "PAYMENT_METHOD": "Способ оплаты"}


def tagset(types):
    return ["O", *(f"{p}-{k}" for k in types for p in ("B", "I"))]


TOKEN = re.compile(r"[^\W_]+(?:[-‑][^\W_]+)*|[^\s]", re.UNICODE)
PHONE_MODEL = re.compile(
    r"\b(?:(?:Samsung\s+)?Galaxy\s+[A-Z]\d{1,3}(?:\s+(?:Ultra|Plus|FE))?"
    r"|iPhone\s+\d{1,2}(?:\s+(?:Pro Max|Pro|Plus|Mini))?"
    r"|(?:Google\s+)?Pixel\s+\d{1,2}(?:\s+(?:Pro|XL))?)\b", re.I,
)
OS_VERSION = re.compile(r"\b(?:iOS|Android)\s+\d{1,2}(?:\.\d{1,2}){0,2}\b(?!\s+Pro\b)", re.I)


def tokens(text):
    return list(TOKEN.finditer(text))


def stem(word):
    w = word.casefold()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "os", "is")):
        return w[:-1]
    return w


def lex_tags(words, lexicon):
    tags = ["O"] * len(words)
    roots = [stem(w) for w in words]
    i = 0
    while i < len(roots):
        for end in range(min(i + 12, len(roots)), i, -1):
            label = lexicon.get(" ".join(roots[i:end]))
            if label:
                tags[i:end] = ["B-" + label] + ["I-" + label] * (end - i - 1)
                break
        i = end
    return tags


WORD_GROUPS = {
    "my our your their the those both its": "det",
    "very really quite constantly randomly correctly properly completely": "modifier",
    "not no never cannot unable invalid no longer": "negation",
    "trouble problem difficulty issues problems": "issue",
    "connect connecting connected connects disconnected disconnecting disconnects": "link",
    "pair pairing": "link",
    "access accessing login open opening load loading reset resetting": "access",
    "slow poor high low bad incorrect wrong terrible unexpected unauthorized": "quality",
    "drops dropped dropping failed fail fails failing freezes freezing crash crashes": "failure",
    "phone device phones devices network wifi wi-fi headset router tablet laptop": "object",
    "app apps website account service voicemail plan password internet data": "object",
}
WORD_CLASS = {word: group for words, group in WORD_GROUPS.items() for word in words.split()}


def features(words, lexicon, problem_lexicon, contextual):
    lower = [w.casefold() for w in words]
    hits = lex_tags(words, lexicon)
    symptoms = lex_tags(words, problem_lexicon)
    seq = []

    for i, w in enumerate(words):
        f = ["bias", "shape=" + re.sub(r"[A-Z]+|[a-z]+|\d+", lambda m: (
            "D" if m[0].isdigit() else "A" if m[0].isupper() else "a"), w),
             "prefix=" + lower[i][:3], "suffix=" + lower[i][-3:]]

        for j in range(max(0, i - 2), min(len(words), i + 3)):
            offset = str(j - i)
            f.extend((offset + ":w=" + lower[j], offset + ":g=" + hits[j],
                      offset + ":symptom=" + symptoms[j]))

        before = lower[max(0, i-6):i]
        if "my" in before:
            f.append("after-my=" + str(before[::-1].index("my") + 1))
        if i:
            f.append("pair-=" + lower[i-1] + "/" + lower[i])
        if i + 1 < len(words):
            f.append("pair+=" + lower[i] + "/" + lower[i+1])
        if contextual:

            for j in range(max(0, i-3), min(len(words), i+4)):
                category = WORD_CLASS.get(lower[j], "-")
                f.extend((f"{j-i}:class={category}", f"{j-i}:root={stem(words[j])}"))

            f.extend((f"left={lower[i-1] if i else '^'}/{WORD_CLASS.get(lower[i], '-')}",
                      f"position={min(i, 3)}"))
        seq.append(f)

    return seq


def from_tags(matches, tags):
    spans = []
    active = None

    for m, tag in zip(matches, tags, strict=True):
        if tag == "O":
            active = None
            continue
        position, label = tag.split("-")

        if position == "I" and active == label:
            spans[-1][1] = m.end()
        else:
            spans.append([m.start(), m.end(), label])

        active = label

    return spans


@lru_cache(maxsize=8)
def bio_predecessors(tags):
    parts = [tag.split("|") for tag in tags]
    starts = [all(not t.startswith("I-") for t in state) for state in parts]
    parents = []

    for state in parts:
        parents.append([i for i, prev in enumerate(parts)
                        if all(not t.startswith("I-") or p in ("B-" + t[2:], t)
                               for p, t in zip(prev, state, strict=True))])

    return starts, parents


def viterbi(emissions, transitions, tags):
    if not emissions:
        return []

    starts, allowed = bio_predecessors(tuple(tags))
    scores = [score if ok else float("-inf") for score, ok in zip(emissions[0], starts)]
    back = []

    for emission in emissions[1:]:
        parents, next_scores = [], []

        for j, candidates in enumerate(allowed):
            value, parent = max((scores[i] + transitions[i][j], i) for i in candidates)
            parents.append(parent)
            next_scores.append(value + emission[j])

        scores = next_scores
        back.append(parents)

    path = [max(range(len(scores)), key=scores.__getitem__)]

    for parents in reversed(back):
        path.append(parents[path[-1]])

    return [tags[k] for k in reversed(path)]


def predict(text, model):
    matches = tokens(text)
    words = [m[0] for m in matches]
    tags = model["tags"]
    emissions = []

    for row in features(words, model["lexicon"], model["problem_lexicon"], model["contextual"]):
        scores = [0.0] * len(tags)

        for key in row:
            for j, weight in model["weights"].get(key, ()):
                scores[j] += weight

        emissions.append(scores)

    path = viterbi(emissions, model["transitions"], tags)
    core, problems = [], []

    for state in path:
        entity, symptom = state.split("|")
        core.append(entity)
        problems.append(symptom)

    return sorted(add_anchors(text, from_tags(matches, core)) + from_tags(matches, problems))


ERROR_QUOTE = re.compile(r'["“]([^"”\n]{2,180})["”]')
ERROR_CUE = re.compile(r"error|message|says?|saying|reads?|shows?|display", re.I)
ERROR_WORD = re.compile(
    r"fail|error|invalid|incorrect|unavailable|unable|unrecognized|not |no |denied|declined"
    r"|expired|exceed|cannot|blocked|unsupported|lost|disconnect|credentials", re.I,
)


AMOUNT = re.compile(
    r"(?:[$€£]\s*\d+(?:[,.]\d+)*|\b\d+(?:[,.]\d+)*\s*(?:USD|EUR|GBP|dollars?|euros?|pounds?)\b)",
    re.I,
)


def add_anchors(text, spans):
    anchors = []

    for m in ERROR_QUOTE.finditer(text):
        if ERROR_CUE.search(text[max(0, m.start()-60):m.start()]) and ERROR_WORD.search(m[1]):
            msg = m[1].strip().rstrip(".!?").rstrip()
            if msg:
                a = text.index(msg, m.start(1))
                anchors.append([a, a + len(msg), "ERROR_MESSAGE"])

    for pattern, kind in ((PHONE_MODEL, "DEVICE"), (OS_VERSION, "OS"), (AMOUNT, "AMOUNT")):
        for m in pattern.finditer(text):
            if all(m.end() <= a or m.start() >= b for a, b, _ in anchors):
                anchors.append([m.start(), m.end(), kind])

    return sorted(anchors + [s for s in spans
                             if all(s[1] <= a or s[0] >= b for a, b, _ in anchors)])


@lru_cache(maxsize=1)
def load_model():
    with gzip.open(Path(__file__).with_name("model.json.gz"), "rt", encoding="utf-8") as file:
        return json.load(file)


def extract_entities(text):
    spans = predict(text, load_model())
    return [dict(start=a, end=b, label=k, text=text[a:b]) for a, b, k in spans]
