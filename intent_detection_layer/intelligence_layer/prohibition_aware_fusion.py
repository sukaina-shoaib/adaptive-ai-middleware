import numpy as np

from scipy.optimize import minimize
from scipy.special import logsumexp

from .decoder import PATTERNS

from .three_state_fusion import (
    create_fusion_features,
    target_indices
)

EPSILON = 1e-10

# Create structured combination scores
def calculate_scores(
    base_probabilities,
    state_probabilities,
    weights
):

    base_probabilities = np.asarray(
        base_probabilities,
        dtype=np.float64
    )

    features = create_fusion_features(
        state_probabilities
    )

    base_scores = np.log(
        np.clip(
            base_probabilities,
            EPSILON,
            1.0
        )
    )

    return base_scores + features @ weights

# Normalize combination probabilities
def predict_probabilities(
    base_probabilities,
    state_probabilities,
    weights
):

    scores = calculate_scores(
        base_probabilities,
        state_probabilities,
        weights
    )

    normalized = (
        scores
        - logsumexp(
            scores,
            axis=1,
            keepdims=True
        )
    )

    return np.exp(normalized)

# Identify combinations violating known
# prohibition annotations
def create_violation_mask(prohibited):

    prohibited = np.asarray(prohibited)

    known_positive = (
        prohibited == 1
    ).astype(int)

    violations = (
        known_positive @ PATTERNS.T
    )

    return violations > 0

# Decode the most probable intent combination
def decode_predictions(probabilities):

    indices = np.argmax(
        probabilities,
        axis=1
    )

    return PATTERNS[indices]

# Train prohibition-aware fusion weights
def train_prohibition_fusion(
    base_probabilities,
    state_probabilities,
    targets,
    prohibited,
    prohibition_strength=1.0,
    regularization=0.1
):

    base_probabilities = np.asarray(
        base_probabilities,
        dtype=np.float64
    )

    state_probabilities = np.asarray(
        state_probabilities,
        dtype=np.float64
    )

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

    # Requested supervision is used only
    # when the complete target is known
    fully_known = np.all(
        targets != -1,
        axis=1
    )

    known_rows = np.where(
        fully_known
    )[0]

    if len(known_rows) == 0:

        raise ValueError(
            "No fully known target annotations."
        )

    correct_indices = target_indices(
        targets[fully_known]
    )

    # Prohibition supervision can also be used
    # when some target annotations are unknown
    negative_rows = np.where(

        np.any(
            prohibited == 1,
            axis=1
        )

    )[0]

    if len(negative_rows) == 0:

        raise ValueError(
            "No positive prohibition annotations."
        )

    violation_mask = create_violation_mask(
        prohibited
    )

    # Detect conflicting supervision
    conflicts = (
        (targets == 1)
        &
        (prohibited == 1)
    )

    if conflicts.any():

        raise ValueError(
            "Conflicting intent annotations."
        )

    features = create_fusion_features(
        state_probabilities
    )

    base_scores = np.log(

        np.clip(
            base_probabilities,
            EPSILON,
            1.0
        )

    )

    # Joint optimization objective
    def objective(weights):

        scores = (

            base_scores
            + features @ weights

        )

        log_normalizer = logsumexp(
            scores,
            axis=1
        )

        # Standard requested-intent loss
        correct_scores = scores[
            known_rows,
            correct_indices
        ]

        intent_loss = np.mean(

            log_normalizer[known_rows]
            - correct_scores

        )

        # Prohibition loss:
        # probability mass assigned to combinations
        # that satisfy all known prohibitions
        negative_scores = scores[
            negative_rows
        ]

        allowed = ~violation_mask[
            negative_rows
        ]

        allowed_scores = np.where(

            allowed,

            negative_scores,

            -np.inf

        )

        allowed_log_mass = logsumexp(

            allowed_scores,

            axis=1

        )

        prohibition_loss = np.mean(

            log_normalizer[negative_rows]

            - allowed_log_mass

        )

        # L2 regularization
        penalty = (

            regularization

            * np.sum(weights ** 2)

        )

        total_loss = (

            intent_loss

            + prohibition_strength
            * prohibition_loss

            + penalty

        )

        return float(total_loss)

    # Learn both weights from data
    result = minimize(

        objective,

        x0=np.zeros(2),

        method="L-BFGS-B",

        bounds=[
            (0.0, 5.0),
            (0.0, 5.0)
        ]

    )

    if not result.success:

        raise RuntimeError(
            result.message
        )

    return {

        "weights": result.x,

        "prohibition_strength":
            prohibition_strength,

        "regularization":
            regularization,

        "training_loss":
            float(result.fun),

        "known_target_records":
            len(known_rows),

        "prohibition_records":
            len(negative_rows)

    }
