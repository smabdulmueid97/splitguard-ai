import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import (  # noqa: E402
    analyse, exact_leaks, find_personal_data, guess_keys, jaccard,
    label_shift, load_rows, luhn_ok, near_leaks, normalise_text,
    render_html, score_report, shingles, within_duplicates,
)


def rows(*texts, label="positive"):
    return [{"text": text, "label": label} for text in texts]


class NormaliseTests(unittest.TestCase):
    def test_case_and_punctuation_fold(self):
        self.assertEqual(normalise_text("The Ferry, Fast!"), "the ferry fast")

    def test_accents_fold(self):
        self.assertEqual(normalise_text("Café résumé"), "cafe resume")

    def test_empty_text(self):
        self.assertEqual(normalise_text(""), "")
        self.assertEqual(normalise_text(None), "")


class LeakTests(unittest.TestCase):
    def test_exact_leak_ignores_case_and_punctuation(self):
        leaks = exact_leaks(["The ferry was fast today"],
                            ["the ferry was fast today!"])
        self.assertEqual(len(leaks), 1)
        self.assertEqual(leaks[0]["test_index"], 0)

    def test_no_exact_leak_for_different_text(self):
        self.assertEqual(exact_leaks(["alpha beta gamma"],
                                     ["delta epsilon zeta"]), [])

    def test_near_leak_final_word_change(self):
        train = ["the evening crossing was calm and the sunset over the water was beautiful"]
        test = ["the evening crossing was calm and the sunset over the water was lovely"]
        leaks = near_leaks(train, test, 0.8)
        self.assertEqual(len(leaks), 1)
        self.assertGreaterEqual(leaks[0]["similarity"], 0.8)

    def test_near_leak_excludes_exact_matches(self):
        text = "the evening crossing was calm and quiet"
        self.assertEqual(near_leaks([text], [text], 0.8), [])

    def test_near_leak_respects_threshold(self):
        train = ["the evening crossing was calm and the sunset over the water was beautiful"]
        test = ["the evening crossing was calm and the sunset over the water was lovely"]
        self.assertEqual(near_leaks(train, test, 0.95), [])

    def test_within_duplicates_counts_repeats(self):
        self.assertEqual(within_duplicates(["a b", "A B!", "c d"]), 1)

    def test_shingles_short_text(self):
        self.assertEqual(shingles(["only", "two"]), {("only", "two")})
        self.assertEqual(shingles([]), set())

    def test_jaccard_edges(self):
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard({1}, set()), 0.0)
        self.assertAlmostEqual(jaccard({1, 2}, {2, 3}), 1 / 3)


class PersonalDataTests(unittest.TestCase):
    def test_email_found_and_masked(self):
        hits = find_personal_data("write to maria.lopez@example.invalid please")
        self.assertEqual(hits[0]["kind"], "email")
        self.assertNotIn("maria.lopez", hits[0]["masked"])

    def test_card_needs_luhn(self):
        self.assertTrue(luhn_ok("4242424242424242"))
        self.assertFalse(luhn_ok("4242424242424241"))
        hits = find_personal_data("card 4242 4242 4242 4242 on file")
        self.assertIn("card", [hit["kind"] for hit in hits])

    def test_plain_numbers_are_not_personal_data(self):
        self.assertEqual(find_personal_data("the ferry carried 240 passengers"), [])

    def test_phone_found(self):
        hits = find_personal_data("call +44 20 7946 0958 after lunch")
        self.assertIn("phone", [hit["kind"] for hit in hits])


class ReportTests(unittest.TestCase):
    def test_clean_split_scores_high(self):
        report = analyse(
            rows("the ferry crossed the harbour before breakfast"),
            rows("a gardener planted roses beside the stone wall"))
        self.assertEqual(report["verdict"], "clean")
        self.assertEqual(report["score"], 100.0)
        self.assertEqual(report["grade"], "A")

    def test_leaked_split_verdict(self):
        text = "the ferry crossed the harbour before breakfast"
        report = analyse(rows(text), rows(text))
        self.assertEqual(report["verdict"], "leaked")
        self.assertEqual(report["exact_leaks"]["count"], 1)

    def test_label_shift_total_variation(self):
        train = rows("a", "b", label="positive") + rows("c", "d", label="negative")
        test = rows("e", "f", "g", "h", label="positive")
        shift = label_shift(train, test, "label")
        self.assertEqual(shift["total_variation"], 0.5)

    def test_score_floor_and_grades(self):
        self.assertEqual(score_report(100, 100, 100, 100, 1.0), (10.0, "F"))
        self.assertEqual(score_report(0, 0, 0, 100, 0.0), (100.0, "A"))
        self.assertEqual(score_report(0, 0, 0, 0, 0.0), (0.0, "F"))

    def test_html_escapes_text(self):
        text = "<script>alert(1)</script> ferry harbour crossing today"
        report = analyse(rows(text), rows(text))
        page = render_html(report)
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)


class LoadTests(unittest.TestCase):
    def test_load_csv(self):
        loaded = load_rows("text,label\nhello world,positive\n", "train.csv")
        self.assertEqual(loaded, [{"text": "hello world", "label": "positive"}])

    def test_load_json_lines(self):
        loaded = load_rows('{"text": "one"}\n{"text": "two"}\n', "train.jsonl")
        self.assertEqual(len(loaded), 2)

    def test_load_json_array(self):
        loaded = load_rows('[{"text": "one", "label": "x"}]', "train.json")
        self.assertEqual(loaded[0]["label"], "x")

    def test_guess_keys(self):
        self.assertEqual(guess_keys([{"sentence": "a", "class": "b"}]),
                         ("sentence", "class"))
        self.assertEqual(guess_keys([]), ("text", None))


if __name__ == "__main__":
    unittest.main()
