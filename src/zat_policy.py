
from collections import deque


class ZATPolicy:
    """
    Zero Trust Access (ZAT) decision and risk scoring.

    The first history weight applies to the newest historical risk.
    Explicit historical_risks must be supplied newest-first.
    Internally stored risks are maintained oldest-first.
    """

    def __init__(
        self,
        allow_threshold=0.85,
        deny_threshold=0.50,
        historical_risk_weight=0.30,
        history_weights=(0.60, 0.40),
    ):
        if not 0 <= deny_threshold < allow_threshold <= 1:
            raise ValueError(
                "Thresholds must satisfy 0 <= deny < allow <= 1."
            )

        if historical_risk_weight < 0:
            raise ValueError(
                "Historical risk weight cannot be negative."
            )

        if (
            not history_weights
            or any(w < 0 for w in history_weights)
            or sum(history_weights) <= 0
        ):
            raise ValueError(
                "History weights must be non-negative "
                "and have a positive sum."
            )

        self.allow_threshold = float(allow_threshold)
        self.deny_threshold = float(deny_threshold)
        self.historical_risk_weight = float(historical_risk_weight)
        self.history_weights = tuple(float(w) for w in history_weights)

        # Stored oldest-first; the newest risk is at the right end.
        self.previous_risks = deque(
            maxlen=len(self.history_weights)
        )

    @staticmethod
    def _validate_probability(value):
        if not 0 <= value <= 1:
            raise ValueError(
                "Benign probability must be between 0 and 1."
            )

    def decide_access(self, benign_probability):
        """Return Allow, Monitor, or Deny."""
        self._validate_probability(benign_probability)

        if benign_probability > self.allow_threshold:
            return "Allow"

        if benign_probability > self.deny_threshold:
            return "Monitor"

        return "Deny"

    def calculate_risk(self, benign_probability, historical_risks=None):
        """
        Risk(t) = 1 - P(benign|t)
                  + lambda * sum(w_i * historical_risk_i)

        Explicit historical_risks are ordered newest-first.
        Internally stored history is ordered oldest-first.
        """
        self._validate_probability(benign_probability)

        if historical_risks is None:
            # Convert internal oldest-first history to newest-first.
            risks = list(reversed(self.previous_risks))
        else:
            # Caller provides newest-first history.
            risks = list(historical_risks)

        if any(not 0 <= risk <= 1 for risk in risks):
            raise ValueError(
                "Historical risk values must be between 0 and 1."
            )

        # Keep only the most recent risks, preserving newest-first order.
        risks = risks[:len(self.history_weights)]
        weights = self.history_weights[:len(risks)]

        historical_component = sum(
            weight * risk
            for weight, risk in zip(weights, risks)
        )

        return (
            1 - benign_probability
            + self.historical_risk_weight * historical_component
        )

    def process_request(self, benign_probability):
        """Calculate a request's decision and risk, then store its risk."""
        decision = self.decide_access(benign_probability)
        risk_score = self.calculate_risk(benign_probability)

        self.previous_risks.append(risk_score)

        return {
            "benign_probability": float(benign_probability),
            "decision": decision,
            "risk_score": float(risk_score),
        }
