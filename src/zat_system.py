
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# Allow Python to import our custom liquid layer.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lnn_model import SimpleLiquidLayer
from zat_policy import ZATPolicy


class LNNZeroTrustSystem:
    """Connect LNN predictions to the ZAT access policy."""

    def __init__(self, model_path=None, policy=None):
        if model_path is None:
            model_path = PROJECT_DIR / "models" / "lnn_phase2_best.keras"

        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "SimpleLiquidLayer": SimpleLiquidLayer
            },
            compile=False,
        )

        self.policy = policy or ZATPolicy()

    def process_request(self, features):
        """
        Process one already-preprocessed network record.

        features must contain exactly 70 scaled feature values.
        """
        features = np.asarray(features, dtype=np.float32)

        if features.shape != (70,):
            raise ValueError(
                f"Expected 70 features, received shape {features.shape}"
            )

        probabilities = self.model.predict(
            features.reshape(1, 70),
            verbose=0,
        )[0]

        # Class 0 = BENIGN; class 1 = attack.
        benign_probability = float(probabilities[0])
        attack_probability = float(probabilities[1])

        result = self.policy.process_request(benign_probability)

        result["attack_probability"] = attack_probability
        result["probabilities_sum"] = float(probabilities.sum())

        return result
