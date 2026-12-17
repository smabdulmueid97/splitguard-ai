"""Planted leak benchmark.

Builds 400 train rows and 200 test rows from invented sentences with a
fixed seed. Into the test split it plants 30 exact copies, 20 near
copies with only the final word changed, and 10 rows carrying an
invented email address. It then scores SplitGuard against those known
planted row numbers and writes results.json plus the benchmark data.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.core import analyse  # noqa: E402

ADJECTIVES = ["quiet", "bright", "narrow", "wooden", "golden", "gentle",
              "rapid", "silent", "curious", "patient", "honest", "steady",
              "amber", "velvet", "crimson", "harbour", "meadow", "copper",
              "willow", "granite", "saffron", "cobalt", "marble", "timber"]
NOUNS = ["baker", "teacher", "sailor", "gardener", "painter", "farmer",
         "musician", "librarian", "carpenter", "photographer", "engineer",
         "poet", "blacksmith", "weaver", "cartographer", "beekeeper",
         "astronomer", "tailor", "watchmaker", "florist", "potter",
         "violinist", "mason", "archivist"]
VERBS = ["walked", "waited", "worked", "travelled", "listened", "painted",
         "studied", "gathered", "wandered", "rested", "searched", "watched",
         "planted", "counted", "carried", "followed", "crossed", "visited",
         "measured", "sketched", "sorted", "repaired", "delivered", "noticed"]
PLACES = ["river", "market", "harbour", "garden", "station", "village",
          "bridge", "library", "orchard", "lighthouse", "workshop", "valley",
          "island", "forest", "museum", "bakery", "observatory", "courtyard",
          "waterfall", "vineyard", "quarry", "meadow", "archive", "terrace"]
OBJECTS = ["lantern", "notebook", "compass", "basket", "umbrella", "camera",
           "violin", "hammer", "teapot", "satchel", "telescope", "keyring",
           "scarf", "ledger", "broom", "kettle", "globe", "chisel",
           "ribbon", "flask", "mirror", "candle", "spade", "envelope"]
TIMES = ["dawn", "noon", "dusk", "midnight", "morning", "evening",
         "sunrise", "sunset", "daybreak", "twilight"]
LABELS = ["positive", "negative", "neutral"]


def sentence(rng: random.Random) -> str:
    return (f"The {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} "
            f"{rng.choice(VERBS)} beside the {rng.choice(PLACES)} "
            f"carrying a {rng.choice(OBJECTS)} and {rng.randint(2, 98)} "
            f"letters before {rng.choice(TIMES)}")


def build() -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(20261217)
    train, seen = [], set()
    while len(train) < 400:
        text = sentence(rng)
        if text not in seen:
            seen.add(text)
            train.append({"text": text, "label": rng.choice(LABELS)})
    test, planted = [], {"exact": [], "near": [], "personal": []}
    while len(test) < 140:
        text = sentence(rng)
        if text not in seen:
            seen.add(text)
            test.append({"text": text, "label": rng.choice(LABELS)})
    for source in rng.sample(range(400), 30):
        planted["exact"].append(len(test))
        test.append({"text": train[source]["text"],
                     "label": train[source]["label"]})
    for source in rng.sample(range(400), 20):
        words = train[source]["text"].split()
        words[-1] = "daylight" if words[-1] != "daylight" else "moonlight"
        planted["near"].append(len(test))
        test.append({"text": " ".join(words), "label": train[source]["label"]})
    for number in range(10):
        planted["personal"].append(len(test))
        test.append({
            "text": f"Please write to person{number}@example.invalid about the parcel",
            "label": "neutral",
        })
    return train, test, planted


def main() -> None:
    train, test, planted = build()
    report = analyse(train, test, example_limit=500)
    found_exact = {item["test_index"] for item in report["exact_leaks"]["examples"]}
    found_near = {item["test_index"] for item in report["near_leaks"]["examples"]}
    found_personal = {item["index"] for item in
                      report["personal_data"]["test_examples"]}
    results = {
        "seed": 20261217,
        "train_rows": len(train),
        "test_rows": len(test),
        "planted_exact": len(planted["exact"]),
        "found_exact": len(found_exact & set(planted["exact"])),
        "planted_near": len(planted["near"]),
        "found_near": len(found_near & set(planted["near"])),
        "planted_personal": len(planted["personal"]),
        "found_personal": len(found_personal & set(planted["personal"])),
        "false_exact": len(found_exact - set(planted["exact"])),
        "false_near": len(found_near - set(planted["near"])),
        "score": report["score"],
        "grade": report["grade"],
        "verdict": report["verdict"],
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (ROOT / "backend" / "data" / "benchmark.json").write_text(json.dumps(
        {"train": train, "test": test, "planted": planted}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
