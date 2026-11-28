import math
from typing import List, Dict, Any

from backend.app.schemas.analysis import RuleResult


class ThreatScorer:
    """
    Calculates a heuristic composite risk index.

    bert_spam_score must be a percentage between 0 and 100.

    The resulting risk score is NOT a calibrated probability
    and must not be interpreted as the probability of an attack.
    """

    SEVERITY_MAPPING = {
        "critical": 95.0,
        "high": 75.0,
        "medium": 45.0,
        "low": 15.0,
    }

    URL_FLAG_SCORES = {
        "insecure http protocol": 20,
        "url shortener service used": 45,
        "suspicious tld": 25,
        "high domain name entropy": 45,
        "ip-based url host": 65,
        "brand impersonation": 70,
        "idn homograph": 75,
        "typosquatting detected": 75,
        "unusually long url": 10,
        "invalid url": 60,
    }

    @staticmethod
    def _clamp(
        value: float,
        minimum: float = 0.0,
        maximum: float = 100.0
    ) -> float:
        return max(minimum, min(value, maximum))

    @staticmethod
    def calculate_rules_score(
        rules: List[RuleResult]
    ) -> float:

        if not rules:
            return 0.0

        scores = []

        for rule in rules:
            severity = str(rule.severity).lower()

            severity_score = ThreatScorer.SEVERITY_MAPPING.get(
                severity, 10.0
            )

            try:
                confidence = float(rule.confidence)
            except (TypeError, ValueError):
                confidence = 0.0

            if not math.isfinite(confidence):
                confidence = 0.0

            confidence = ThreatScorer._clamp(
                confidence, 0.0, 1.0
            )

            scores.append(severity_score * confidence)

        scores.sort(reverse=True)

        score = scores[0]

        # Diminishing returns for additional findings.
        for extra_score in scores[1:4]:
            score += extra_score * 0.12

        return round(
            ThreatScorer._clamp(score), 2
        )

    @staticmethod
    def calculate_urls_score(
        url_findings: List[Any]
    ) -> float:

        if not url_findings:
            return 0.0

        per_url_scores = []

        for finding in url_findings:

            if isinstance(finding, dict):
                get = finding.get
            else:
                get = lambda key, default=None: getattr(
                    finding, key, default
                )

            flags = get("flags", []) or []

            if isinstance(flags, str):
                flags = [flag.strip() for flag in flags.split(",")]

            scores = []

            for flag in flags:
                flag_text = str(flag).lower()

                for keyword, score in ThreatScorer.URL_FLAG_SCORES.items():
                    if keyword in flag_text:
                        scores.append(score)

            if get("is_suspicious", False):
                # Use the strongest recognized flag.
                # Fall back to 20 for unrecognized suspicious findings.
                per_url_scores.append(
                    max(scores, default=20)
                )

        return float(max(per_url_scores, default=0))

    @staticmethod
    def compute_risk_score(
        bert_spam_score: float,
        rules: List[RuleResult],
        url_findings: List[Any]
    ) -> Dict[str, Any]:

        # Input contract: BERT spam percentage from 0 to 100.
        try:
            bert_score = float(bert_spam_score)
        except (TypeError, ValueError):
            raise ValueError(
                "BERT score must be a numeric percentage."
            )

        if not math.isfinite(bert_score):
            raise ValueError(
                "BERT score must be a finite number."
            )

        bert_score = ThreatScorer._clamp(bert_score)

        rules_score = ThreatScorer.calculate_rules_score(rules)

        urls_score = ThreatScorer.calculate_urls_score(
            url_findings
        )

        components = [
            ("bert", bert_score, 0.60),
            ("rules", rules_score, 0.25),
        ]

        # Exclude URL weight if no URL findings were supplied.
        if url_findings:
            components.append(
                ("urls", urls_score, 0.15)
            )

        total_weight = sum(
            weight for _, _, weight in components
        )

        risk = sum(
            score * weight
            for _, score, weight in components
        ) / total_weight

        risk = round(
            ThreatScorer._clamp(risk), 2
        )

        if risk >= 70:
            verdict = "⚠️ High Phishing Risk"
        elif risk >= 40:
            verdict = "🟡 Suspicious"
        else:
            verdict = "✅ Safe"

        return {
            "risk_score": risk,
            "verdict": verdict,
            "score_type": "heuristic_composite_risk_index",
            "breakdown": {
                "bert_score": round(bert_score, 2),
                "rules_score": rules_score,
                "urls_score": urls_score,
            },
        }
