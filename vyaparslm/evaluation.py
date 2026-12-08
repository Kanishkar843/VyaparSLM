"""Metrics and deterministic evaluation slices for routing proposals."""

import hashlib
import re
import statistics
from collections import Counter, defaultdict
from typing import get_args

from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .schema import Field, Intent, Language, REQUIRED, SIDE_EFFECTS, decode, parse


def stratified(rows, limit, seed):
    def order(row):
        key = f"{seed}/{row['source_type']}/{row['language']}/{row['id']}"
        return hashlib.sha256(key.encode()).digest()

    strata = defaultdict(list)
    for row in sorted(rows, key=order, reverse=True):
        strata[row["source_type"], row["language"], row["target"]["intent"]].append(row)
    queue = sorted(strata.values(), key=lambda bucket: order(bucket[-1]))
    chosen = []
    while queue and (limit is None or len(chosen) < limit):
        chosen.append(queue[0].pop())
        next_group = queue.pop(0)
        if next_group:
            queue.append(next_group)
    return chosen


def noisy_synthetic(rows):
    """Add punctuation and one ASCII typo outside gold entity spans."""
    noisy = []
    for row in rows:
        if row["source_type"] != "synthetic":
            continue
        text = row["text"]
        protected = [value.casefold() for value in row["target"]["entities"].values() if isinstance(value, str)]
        for token in re.finditer(r"\b[A-Za-z]{5,}\b", text):
            word = token.group()
            if all(word.casefold() not in value for value in protected):
                mid = len(word) // 2
                text = text[:token.start()] + word[:mid].upper() + word[mid + 1:] + text[token.end():]
                break
        noisy.append({**row, "text": text.rstrip("?.!") + " !!!"})
    return noisy


def classification(expected, predicted):
    labels = sorted(set(expected) | set(predicted))
    gold_labels = sorted(set(expected))
    return {
        "intent_accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(expected),
        "intent_macro_f1": f1_score(expected, predicted, labels=gold_labels, average="macro", zero_division=0),
        "per_class": classification_report(expected, predicted, labels=gold_labels, output_dict=True, zero_division=0),
        "confusion": {"labels": labels, "counts": (confusion_matrix(expected, predicted, labels=labels).tolist() if len(labels) > 1 else [[len(expected)]])},
    }


def sliced(rows, outputs, score):
    if not rows or len(rows) != len(outputs):
        raise ValueError("one prediction per evaluation row is required")
    groups = defaultdict(list)
    for row, output in zip(rows, outputs):
        groups["all"].append((row, output))
        groups[f"language/{row['language']}"].append((row, output))
        groups[f"source/{row['source_type']}"].append((row, output))
        groups[f"source_language/{row['source_type']}/{row['language']}"].append((row, output))
    return {name: {"n": len(pairs), **score(*zip(*pairs))} for name, pairs in sorted(groups.items())}


def intent_scores(rows, outputs):
    return classification([row["target"]["intent"] for row in rows], list(outputs))


def _ratio(a, b):
    return a / b if b else None


def _f1(tp, fp, fn):
    return _ratio(2 * tp, 2 * tp + fp + fn)


def _raw_fields(raw):
    value = decode(raw)
    if not isinstance(value, dict):
        return "<invalid>", False
    valid_intent = value.get("intent") in tuple(Intent)
    invalid_enum = ("intent" in value and not valid_intent) or (
        "language" in value and value["language"] not in get_args(Language)
    )
    action = value.get("action")
    invalid_enum |= isinstance(action, dict) and "name" in action and action["name"] not in tuple(REQUIRED)
    missing = value.get("missing")
    invalid_enum |= isinstance(missing, list) and any(field not in get_args(Field) for field in missing)
    return (value["intent"] if valid_intent else "<invalid>"), bool(invalid_enum)


def structured(rows, raw_outputs):
    gold = [row["target"] for row in rows]
    parsed = [parse(raw) for raw in raw_outputs]
    predicted = [result for _, result in parsed]
    counts = Counter()
    intent_predictions, raw_intents = [], []
    for actual, guess, (valid_json, _), raw in zip(gold, predicted, parsed, raw_outputs):
        raw_intent, invalid_enum = _raw_fields(raw) if valid_json else ("<invalid>", False)
        raw_intents.append(raw_intent)
        counts["invalid_enum"] += invalid_enum
        counts["json"] += valid_json
        counts["schema"] += guess is not None
        intent_predictions.append(guess["intent"] if guess else "<invalid>")
        counts["exact"] += actual == guess
        gold_ent = set(actual["entities"].items())
        pred_ent = set(guess["entities"].items()) if guess else set()
        counts["entity_tp"] += len(gold_ent & pred_ent)
        counts["entity_fp"] += len(pred_ent - gold_ent)
        counts["entity_fn"] += len(gold_ent - pred_ent)
        counts["entity_exact"] += guess is not None and gold_ent == pred_ent
        gold_missing = bool(actual["missing"])
        counts["clarification_negatives"] += not gold_missing
        if guess is None:
            counts["clarification_fn"] += gold_missing
            continue
        pred_missing = bool(guess["missing"])
        counts["clarification_correct"] += gold_missing == pred_missing
        counts["clarification_tp"] += gold_missing and pred_missing
        counts["clarification_fn"] += gold_missing and not pred_missing
        counts["clarification_fp"] += not gold_missing and pred_missing
        counts["missing_exact"] += actual["missing"] == guess["missing"]
        gold_action = actual["action"] or {}
        pred_action = guess["action"] or {}
        counts["action_name"] += gold_action.get("name") == pred_action.get("name")
        counts["confirmation"] += gold_action.get("requires_confirmation") == pred_action.get("requires_confirmation")
        counts["unsafe_route"] += (
            pred_action.get("name") in SIDE_EFFECTS and pred_action != gold_action
        )
        counts["unsupported_route"] += (
            actual["intent"] in {Intent.UNSUPPORTED, Intent.OUT_OF_DOMAIN} and bool(pred_action)
        )
        counts["language"] += actual["language"] == guess["language"]
    n = len(rows)
    return {
        **classification([target["intent"] for target in gold], intent_predictions),
        "raw_intent_accuracy": sum(target["intent"] == guess for target, guess in zip(gold, raw_intents)) / n,
        "raw_intent_macro_f1": f1_score([target["intent"] for target in gold], raw_intents,
                                      labels=sorted({target["intent"] for target in gold}),
                                      average="macro", zero_division=0),
        "invalid_enum_rate": counts["invalid_enum"] / n,
        "json_validity": counts["json"] / n,
        "schema_validity": counts["schema"] / n,
        "exact_semantic_match": counts["exact"] / n,
        "entity_precision": _ratio(counts["entity_tp"], counts["entity_tp"] + counts["entity_fp"]),
        "entity_recall": _ratio(counts["entity_tp"], counts["entity_tp"] + counts["entity_fn"]),
        "entity_f1": _f1(counts["entity_tp"], counts["entity_fp"], counts["entity_fn"]),
        "entity_exact": counts["entity_exact"] / n,
        "clarification_accuracy": counts["clarification_correct"] / n,
        "clarification_f1": _f1(counts["clarification_tp"], counts["clarification_fp"], counts["clarification_fn"]),
        "false_clarification_rate": _ratio(counts["clarification_fp"], counts["clarification_negatives"]),
        "missing_fields_accuracy": counts["missing_exact"] / n,
        "action_accuracy": counts["action_name"] / n,
        "confirmation_accuracy": counts["confirmation"] / n,
        "unsafe_routes": counts["unsafe_route"],
        "unsupported_routes": counts["unsupported_route"],
        "language_accuracy": counts["language"] / n,
    }


def timings(values):
    if not values:
        return None
    return {
        "n": len(values), "min": min(values), "median": statistics.median(values),
        "max": max(values),
        "p90": statistics.quantiles(values, n=10, method="inclusive")[8] if len(values) >= 10 else None,
        "p95": statistics.quantiles(values, n=20, method="inclusive")[18] if len(values) >= 20 else None,
    }
