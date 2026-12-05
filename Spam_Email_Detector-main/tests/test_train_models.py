import unittest

import pandas as pd

from train_models import clean_rows, normalize_label, _read_uci_collection


class LabelNormalizationTests(unittest.TestCase):
    def test_maps_text_and_numeric_labels_to_spam_positive(self):
        self.assertEqual(normalize_label("spam"), 1)
        self.assertEqual(normalize_label("ham"), 0)
        self.assertEqual(normalize_label("1"), 1)
        self.assertEqual(normalize_label("0"), 0)

    def test_rejects_unknown_labels(self):
        with self.assertRaises(ValueError):
            normalize_label("maybe")


class CleaningTests(unittest.TestCase):
    def test_reads_uci_messages_with_quote_characters_and_embedded_tabs(self):
        rows = _read_uci_collection(
            b'spam\tMessage with "quote"\nham\tMessage\twith tab\n',
            "collection.zip::SMSSpamCollection",
        )

        self.assertEqual(rows["message"].tolist(), ['Message with "quote"', "Message\twith tab"])

    def test_normalizes_text_and_removes_empty_and_duplicate_rows(self):
        rows = pd.DataFrame(
            [
                {"label": "spam", "message": "  Claim\t your prize  ", "source": "a"},
                {"label": "1", "message": "claim your prize", "source": "b"},
                {"label": "ham", "message": "  ", "source": "a"},
                {"label": "ham", "message": "Hello there", "source": "a"},
            ]
        )

        cleaned, summary = clean_rows([rows])

        self.assertEqual(cleaned["message"].tolist(), ["Claim your prize", "Hello there"])
        self.assertEqual(cleaned["label"].tolist(), [1, 0])
        self.assertEqual(summary["empty_rows_removed"], 1)
        self.assertEqual(summary["duplicate_rows_removed"], 1)
        self.assertEqual(summary["class_counts"], {"ham": 1, "spam": 1})

    def test_rejects_duplicate_text_with_conflicting_labels(self):
        rows = pd.DataFrame(
            [
                {"label": "spam", "message": "same text", "source": "a"},
                {"label": "ham", "message": "same text", "source": "b"},
            ]
        )

        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            clean_rows([rows])


if __name__ == "__main__":
    unittest.main()
