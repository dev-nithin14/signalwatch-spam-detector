import re


SECTOR_PROFILES = {
    "SMS & messaging": {
        "icon": ":material/sms:",
        "description": "Prize claims, premium replies, and urgent message lures.",
        "rules": [
            (
                "Prize or giveaway lure",
                r"\b(?:you(?:'ve| have)? won|winner|prize|lottery|claim your|free gift|cash reward)\b",
                18,
            ),
            (
                "Premium reply or callback",
                r"\b(?:reply|text|call)\b.{0,30}\b(?:claim|stop|win|prize|now)\b|\b(?:090\d{7,}|premium rate)\b",
                22,
            ),
            (
                "Unusual payment request",
                r"\b(?:pay|send|transfer)\b.{0,30}\b(?:fee|deposit|money|cash|gift card)\b",
                20,
            ),
        ],
    },
    "Email & phishing": {
        "icon": ":material/mark_email_unread:",
        "description": "Credential harvesting, impersonation, and risky attachments.",
        "rules": [
            (
                "Credential or account verification",
                r"\b(?:password|sign in|log ?in|verify your account|confirm your account|security code|one.time code)\b",
                28,
            ),
            (
                "Account threat or impersonation",
                r"\b(?:account (?:will be|has been) (?:locked|suspended|closed)|unusual activity|IT support|mailbox full|administrator)\b",
                22,
            ),
            (
                "Unexpected attachment",
                r"\b(?:open|view|download|enable)\b.{0,25}\b(?:attachment|document|invoice|macro)\b",
                20,
            ),
        ],
    },
    "Banking & payments": {
        "icon": ":material/account_balance:",
        "description": "One-time codes, payment redirection, and account takeover cues.",
        "rules": [
            (
                "Sensitive code or card details",
                r"\b(?:otp|one.time password|pin|cvv|card number|bank details|verification code)\b",
                30,
            ),
            (
                "Transfer, fee, or refund pressure",
                r"\b(?:wire|transfer|refund|payment|fee|deposit)\b.{0,35}\b(?:now|immediately|urgent|account|bank|release|confirm)\b",
                24,
            ),
            (
                "Bank impersonation or account alert",
                r"\b(?:your bank|bank alert|fraud department|suspicious transaction|account blocked|account frozen)\b",
                22,
            ),
        ],
    },
    "Shopping & delivery": {
        "icon": ":material/local_shipping:",
        "description": "Fake delivery updates, order issues, and too-good-to-be-true offers.",
        "rules": [
            (
                "Delivery or customs action",
                r"\b(?:package|parcel|delivery|shipment|tracking)\b.{0,35}\b(?:failed|held|fee|customs|redeliver|reschedule|address)\b",
                26,
            ),
            (
                "Unexpected delivery fee",
                r"\b(?:pay|payment)\b.{0,20}\b(?:customs|redelivery|delivery|release)\s+fee\b|\b(?:customs|redelivery|delivery)\s+fee\b",
                22,
            ),
            (
                "Order or payment problem",
                r"\b(?:order|purchase|payment)\b.{0,30}\b(?:cancelled|canceled|failed|refund|confirm|problem)\b",
                22,
            ),
            (
                "Unrealistic deal or free offer",
                r"\b(?:exclusive|limited offer|flash sale|free)\b.{0,30}\b(?:iphone|prize|gift|deal|offer|reward)\b",
                18,
            ),
        ],
    },
    "Social & job scams": {
        "icon": ":material/groups:",
        "description": "Fake recruitment, upfront-fee jobs, and investment promises.",
        "rules": [
            (
                "Unsolicited job or easy-income pitch",
                r"\b(?:work from home|remote job|hiring now|job offer|easy income|earn \d+)\b",
                20,
            ),
            (
                "Upfront job or training fee",
                r"\b(?:registration|training|application|placement)\s+fee\b|\bpay\b.{0,25}\b(?:to start|to apply|for training)\b",
                28,
            ),
            (
                "Guaranteed investment returns",
                r"\b(?:guaranteed|risk.free|double your|daily returns|crypto profits|investment returns)\b",
                28,
            ),
            (
                "Social account verification lure",
                r"\b(?:verify|restore|unlock)\b.{0,25}\b(?:instagram|facebook|account|followers|blue tick)\b",
                22,
            ),
        ],
    },
}

_GENERIC_RULES = [
    (
        "Suspicious link",
        r"(?i)\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|info|biz|co|io|ly|in|ru|xyz)\b",
        14,
    ),
    (
        "Urgent language",
        r"(?i)\b(?:urgent|immediately|expires?|limited time|act fast|act now|final notice|don't delay|do not delay)\b",
        10,
    ),
]


def analyze_sector_signals(
    message: str, sector: str
) -> tuple[int, list[dict[str, object]]]:
    """Score matched sector and generic indicators; this is not a probability."""
    if sector not in SECTOR_PROFILES:
        raise ValueError(f"Unknown threat sector: {sector}")

    rules = _GENERIC_RULES + SECTOR_PROFILES[sector]["rules"]
    signals = [
        {"label": label, "weight": weight}
        for label, pattern, weight in rules
        if re.search(pattern, message, flags=re.IGNORECASE)
    ]
    score = min(100, sum(int(signal["weight"]) for signal in signals))
    return score, signals
