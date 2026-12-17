"""SplitGuard engine.

Checks a train split against a test split for exact leakage, near
duplicate leakage, personal data, and label shift. Standard library
only, no network calls, nothing stored.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-])\d{3,4}[\s-]\d{4}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalise_text(text: str) -> str:
    """Lowercase, fold accents and punctuation away, collapse spacing."""
    folded = unicodedata.normalize("NFKD", str(text or ""))
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return " ".join(TOKEN_RE.findall(folded.lower()))


def tokens_of(text: str) -> list[str]:
    return normalise_text(text).split()


def shingles(tokens: list[str], size: int = 3) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    if len(tokens) < size:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def jaccard(left: set, right: set) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def luhn_ok(digits: str) -> bool:
    total = 0
    for index, ch in enumerate(reversed(digits)):
        value = int(ch)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return bool(digits) and total % 10 == 0


def mask(value: str) -> str:
    value = value.strip()
    if len(value) <= 4:
        return "***"
    return value[:2] + "***" + value[-2:]


def find_personal_data(text: str) -> list[dict]:
    """Return masked personal data hits. Raw values never leave here."""
    hits = []
    for match in EMAIL_RE.finditer(text or ""):
        hits.append({"kind": "email", "masked": mask(match.group())})
    card_spans = []
    for match in CARD_RE.finditer(text or ""):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            card_spans.append(match.span())
            hits.append({"kind": "card", "masked": mask(digits)})
    for match in PHONE_RE.finditer(text or ""):
        if any(start <= match.start() < end for start, end in card_spans):
            continue
        digits = re.sub(r"\D", "", match.group())
        if 9 <= len(digits) <= 15:
            hits.append({"kind": "phone", "masked": mask(match.group())})
    return hits


def _texts(rows: list[dict], text_key: str) -> list[str]:
    return [str(row.get(text_key, "") or "") for row in rows]


def exact_leaks(train_texts: list[str], test_texts: list[str]) -> list[dict]:
    train_index: dict[str, int] = {}
    for index, text in enumerate(train_texts):
        key = hashlib.sha256(normalise_text(text).encode()).hexdigest()
        train_index.setdefault(key, index)
    leaks = []
    for index, text in enumerate(test_texts):
        normalised = normalise_text(text)
        if not normalised:
            continue
        key = hashlib.sha256(normalised.encode()).hexdigest()
        if key in train_index:
            leaks.append({
                "train_index": train_index[key],
                "test_index": index,
                "text": text[:160],
            })
    return leaks


def near_leaks(train_texts: list[str], test_texts: list[str],
               threshold: float = 0.8) -> list[dict]:
    """Near duplicates by 3 word shingle Jaccard, via an inverted index.

    Only train rows sharing at least one shingle with a test row are
    scored, so the check stays fast on large splits. Exact matches are
    excluded here because exact_leaks already reports them.
    """
    train_shingles = [shingles(tokens_of(text)) for text in train_texts]
    train_normalised = [normalise_text(text) for text in train_texts]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for train_pos, shingle_set in enumerate(train_shingles):
        for shingle in shingle_set:
            index[shingle].append(train_pos)

    leaks = []
    for test_pos, text in enumerate(test_texts):
        test_shingles = shingles(tokens_of(text))
        if not test_shingles:
            continue
        candidates: Counter = Counter()
        for shingle in test_shingles:
            for train_pos in index.get(shingle, []):
                candidates[train_pos] += 1
        best = None
        for train_pos, shared in candidates.items():
            if train_normalised[train_pos] == normalise_text(text):
                continue
            score = jaccard(test_shingles, train_shingles[train_pos])
            if score >= threshold and (best is None or score > best["similarity"]):
                best = {
                    "train_index": train_pos,
                    "test_index": test_pos,
                    "similarity": round(score, 4),
                    "shared_shingles": shared,
                    "text": text[:160],
                }
        if best:
            leaks.append(best)
    leaks.sort(key=lambda item: item["similarity"], reverse=True)
    return leaks


def within_duplicates(texts: list[str]) -> int:
    seen: set[str] = set()
    duplicates = 0
    for text in texts:
        normalised = normalise_text(text)
        if not normalised:
            continue
        if normalised in seen:
            duplicates += 1
        seen.add(normalised)
    return duplicates


def label_shift(train_rows: list[dict], test_rows: list[dict],
                label_key: str | None) -> dict:
    if not label_key:
        return {"labels": {}, "total_variation": 0.0}
    train_counts = Counter(str(row.get(label_key, "")) for row in train_rows
                           if str(row.get(label_key, "")) != "")
    test_counts = Counter(str(row.get(label_key, "")) for row in test_rows
                          if str(row.get(label_key, "")) != "")
    if not train_counts or not test_counts:
        return {"labels": {}, "total_variation": 0.0}
    labels = {}
    distance = 0.0
    for label in sorted(set(train_counts) | set(test_counts)):
        train_share = train_counts[label] / sum(train_counts.values())
        test_share = test_counts[label] / sum(test_counts.values())
        distance += abs(train_share - test_share)
        labels[label] = {
            "train_count": train_counts[label],
            "test_count": test_counts[label],
            "train_share": round(train_share, 4),
            "test_share": round(test_share, 4),
        }
    return {"labels": labels, "total_variation": round(distance / 2, 4)}


def length_stats(texts: list[str]) -> dict:
    lengths = [len(tokens_of(text)) for text in texts]
    if not lengths:
        return {"rows": 0, "mean_words": 0.0, "median_words": 0.0,
                "min_words": 0, "max_words": 0, "empty_rows": 0}
    return {
        "rows": len(lengths),
        "mean_words": round(statistics.mean(lengths), 2),
        "median_words": float(statistics.median(lengths)),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "empty_rows": sum(1 for value in lengths if value == 0),
    }


def score_report(exact_count: int, near_count: int, personal_rows: int,
                 test_rows: int, total_variation: float) -> tuple[float, str]:
    """Penalty weights are stated here so the score can be audited.

    Exact leakage costs 300 times its share of the test split, capped
    at 50 points. Near leakage costs 150 times its share, capped at
    20. Personal data in the test split costs 60 times its share,
    capped at 10. Label shift costs 20 times total variation, capped
    at 10. The floor is 0.
    """
    if test_rows <= 0:
        return 0.0, "F"
    penalty = (
        min(50.0, 300.0 * exact_count / test_rows)
        + min(20.0, 150.0 * near_count / test_rows)
        + min(10.0, 60.0 * personal_rows / test_rows)
        + min(10.0, 20.0 * total_variation)
    )
    score = round(max(0.0, 100.0 - penalty), 1)
    grade = ("A" if score >= 90 else "B" if score >= 75 else
             "C" if score >= 60 else "D" if score >= 40 else "F")
    return score, grade


def analyse(train_rows: list[dict], test_rows: list[dict],
            text_key: str = "text", label_key: str | None = "label",
            threshold: float = 0.8, example_limit: int = 20) -> dict:
    train_texts = _texts(train_rows, text_key)
    test_texts = _texts(test_rows, text_key)
    exact = exact_leaks(train_texts, test_texts)
    near = near_leaks(train_texts, test_texts, threshold)
    personal_train = [{"index": i, "hits": find_personal_data(text)}
                      for i, text in enumerate(train_texts)
                      if find_personal_data(text)]
    personal_test = [{"index": i, "hits": find_personal_data(text)}
                     for i, text in enumerate(test_texts)
                     if find_personal_data(text)]
    shift = label_shift(train_rows, test_rows, label_key)
    score, grade = score_report(len(exact), len(near), len(personal_test),
                                len(test_rows), shift["total_variation"])
    leaked = len(exact) + len(near)
    verdict = ("leaked" if exact else
               "review" if near or personal_test or shift["total_variation"] >= 0.2
               else "clean")
    return {
        "verdict": verdict,
        "score": score,
        "grade": grade,
        "threshold": threshold,
        "train": length_stats(train_texts),
        "test": length_stats(test_texts),
        "exact_leaks": {"count": len(exact),
                        "share_of_test": round(len(exact) / len(test_rows), 4) if test_rows else 0.0,
                        "examples": exact[:example_limit]},
        "near_leaks": {"count": len(near),
                       "share_of_test": round(len(near) / len(test_rows), 4) if test_rows else 0.0,
                       "examples": near[:example_limit]},
        "leaked_test_rows": leaked,
        "within_train_duplicates": within_duplicates(train_texts),
        "within_test_duplicates": within_duplicates(test_texts),
        "personal_data": {
            "train_rows": len(personal_train),
            "test_rows": len(personal_test),
            "train_examples": personal_train[:example_limit],
            "test_examples": personal_test[:example_limit],
        },
        "label_shift": shift,
    }


def load_rows(content: str, filename: str = "") -> list[dict]:
    """Parse CSV, JSON lines, or a JSON array of objects."""
    stripped = content.strip()
    if not stripped:
        return []
    if filename.endswith(".jsonl") or (
            stripped.startswith("{") and "\n{" in stripped):
        return [json.loads(line) for line in stripped.splitlines() if line.strip()]
    if stripped.startswith("["):
        data = json.loads(stripped)
        return [row if isinstance(row, dict) else {"text": str(row)} for row in data]
    reader = csv.DictReader(io.StringIO(content))
    if reader.fieldnames and len(reader.fieldnames) >= 1:
        return [dict(row) for row in reader]
    return [{"text": line} for line in content.splitlines() if line.strip()]


def guess_keys(rows: list[dict]) -> tuple[str, str | None]:
    if not rows:
        return "text", None
    keys = list(rows[0].keys())
    text_key = next((k for k in ("text", "sentence", "content", "review",
                                 "question", "input") if k in keys), keys[0])
    label_key = next((k for k in ("label", "class", "category", "target")
                      if k in keys), None)
    return text_key, label_key


def render_html(report: dict) -> str:
    def rows(items: list[dict], extra: str = "") -> str:
        if not items:
            return "<p>None found.</p>"
        body = "".join(
            f"<tr><td>{item['train_index']}</td><td>{item['test_index']}</td>"
            f"{extra.format(**item) if extra else ''}"
            f"<td>{html.escape(item['text'])}</td></tr>" for item in items)
        return f"<table><tr><th>Train row</th><th>Test row</th>{'<th>Similarity</th>' if extra else ''}<th>Test text</th></tr>{body}</table>"

    shift_rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{data['train_share']:.1%}</td>"
        f"<td>{data['test_share']:.1%}</td></tr>"
        for label, data in report["label_shift"]["labels"].items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>SplitGuard report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#17202a}}
table{{border-collapse:collapse;width:100%;margin:12px 0}}td,th{{border:1px solid #ccd;padding:6px 8px;text-align:left}}
.score{{font-size:44px;font-weight:700}}</style></head><body>
<h1>SplitGuard report</h1>
<p class="score">{report['score']} / 100, grade {report['grade']}</p>
<p>Verdict: <strong>{html.escape(report['verdict'])}</strong>. Train rows: {report['train']['rows']}.
Test rows: {report['test']['rows']}. Near duplicate threshold: {report['threshold']}.</p>
<h2>Exact leaks: {report['exact_leaks']['count']}</h2>{rows(report['exact_leaks']['examples'])}
<h2>Near leaks: {report['near_leaks']['count']}</h2>{rows(report['near_leaks']['examples'], '<td>{similarity}</td>')}
<h2>Personal data</h2>
<p>Train rows with hits: {report['personal_data']['train_rows']}.
Test rows with hits: {report['personal_data']['test_rows']}. Values are masked in the JSON report.</p>
<h2>Label shift</h2>
<p>Total variation distance: {report['label_shift']['total_variation']}.</p>
<table><tr><th>Label</th><th>Train share</th><th>Test share</th></tr>{shift_rows}</table>
</body></html>"""
