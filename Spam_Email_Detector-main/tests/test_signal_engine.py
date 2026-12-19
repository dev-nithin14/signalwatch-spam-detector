import unittest

from signal_engine import SECTOR_PROFILES, analyze_sector_signals


class SectorSignalTests(unittest.TestCase):
    def test_sector_profiles_detect_relevant_patterns(self):
        examples = {
            "SMS & messaging": "You won a prize! Reply now to claim your cash reward.",
            "Email & phishing": "Verify your account password or your account will be locked.",
            "Banking & payments": "Bank alert: share your OTP and PIN immediately.",
            "Shopping & delivery": "Your package delivery failed; pay the customs fee to redeliver.",
            "Social & job scams": "Remote job offer: pay a registration fee for guaranteed daily returns.",
        }

        for sector, message in examples.items():
            with self.subTest(sector=sector):
                score, signals = analyze_sector_signals(message, sector)
                self.assertGreaterEqual(score, 40)
                self.assertTrue(signals)

    def test_generic_link_signal_is_included_across_sectors(self):
        for sector in SECTOR_PROFILES:
            with self.subTest(sector=sector):
                _, signals = analyze_sector_signals("Visit https://example.com", sector)
                self.assertIn("Suspicious link", [signal["label"] for signal in signals])

    def test_sector_specific_indicator_only_matches_its_relevant_profile(self):
        message = "Your OTP is 123456."
        _, banking_signals = analyze_sector_signals(message, "Banking & payments")
        _, shopping_signals = analyze_sector_signals(message, "Shopping & delivery")

        self.assertIn(
            "Sensitive code or card details",
            [signal["label"] for signal in banking_signals],
        )
        self.assertEqual(shopping_signals, [])

    def test_unknown_sector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown threat sector"):
            analyze_sector_signals("hello", "Unknown")

    def test_clean_message_has_no_signal_score(self):
        score, signals = analyze_sector_signals(
            "The meeting starts at three. See you there.", "Email & phishing"
        )
        self.assertEqual(score, 0)
        self.assertEqual(signals, [])


if __name__ == "__main__":
    unittest.main()
