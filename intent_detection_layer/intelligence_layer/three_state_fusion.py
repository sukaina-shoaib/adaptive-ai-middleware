import numpy as np

from scipy.special import softmax
from scipy.optimize import minimize

from .decoder import PATTERNS

EPSILON = 1e-10

# Convert label probabilities into probabilities
# for all 32 possible intent combinations
def combination_distribution(requested):

    requested = np.clip(
        requested,
        EPSILON,
        1 - EPSILON
    )

    scores = (

        np.log(requested) @ PATTERNS.T

        +

        np.log1p(-requested) @ (
            1 - PATTERNS
        ).T

    )

    return softmax(
        scores,
        axis=1
    )

# Extract requested and prohibited evidence
# from three-state probabilities
def create_fusion_features(state_probabilities):

    probabilities = np.asarray(
        state_probabilities,
        dtype=np.float64
    )

    requested = np.clip(

        probabilities[:, :, 1],

        EPSILON,

        1 - EPSILON

    )

    prohibited = np.clip(

        probabilities[:, :, 2],

        EPSILON,

        1 - EPSILON

    )

    # Requested evidence
    requested_evidence = (

        np.log(requested) @ PATTERNS.T

        +

        np.log1p(-requested) @ (
            1 - PATTERNS
        ).T

    )

    # Prohibition evidence:
    # combinations containing strongly prohibited
    # intents receive lower scores
    prohibition_evidence = (

        np.log1p(-prohibited) @ PATTERNS.T

    )

    features = np.stack(

        [
            requested_evidence,
            prohibition_evidence
        ],

        axis=2

    )

    return features

# Combine frozen V39 and V40 evidence
def fusion_probabilities(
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

    weights = np.asarray(

        weights,

        dtype=np.float64

    )

    base_scores = np.log(

        np.clip(
            base_probabilities,
            EPSILON,
            1.0
        )

    )

    correction = features @ weights

    final_scores = (

        base_scores + correction

    )

    return softmax(

        final_scores,

        axis=1

    )

# Convert target vectors into combination indices
def target_indices(targets):

    targets = np.asarray(targets)

    matches = np.all(

        targets[:, None, :]

        ==

        PATTERNS[None, :, :],

        axis=2

    )

    if not np.all(
        matches.sum(axis=1) == 1
    ):

        raise ValueError(
            "Invalid target combinations."
        )

    return matches.argmax(axis=1)

# Learn fusion weights using calibration records
def train_fusion_weights(
    base_probabilities,
    state_probabilities,
    targets,
    regularization=0.1,
    mode="joint"
):

    targets = np.asarray(targets)

    fully_known = np.all(

        targets != -1,

        axis=1

    )

    base = base_probabilities[
        fully_known
    ]

    states = state_probabilities[
        fully_known
    ]

    actual = targets[
        fully_known
    ]

    indices = target_indices(actual)

    if len(indices) == 0:

        raise ValueError(
            "No fully known calibration targets."
        )

    rows = np.arange(len(indices))

    def objective(weights):

        probabilities = fusion_probabilities(

            base,

            states,

            weights

        )

        correct_probabilities = probabilities[

            rows,

            indices

        ]

        loss = -np.mean(

            np.log(

                np.clip(

                    correct_probabilities,

                    EPSILON,

                    1.0

                )

            )

        )

        penalty = (

            regularization

            * np.sum(weights ** 2)

        )

        return float(
            loss + penalty
        )

    if mode == "requested":

        bounds = [
            (0.0, 5.0),
            (0.0, 0.0)
        ]

    elif mode == "prohibition":

        bounds = [
            (0.0, 0.0),
            (0.0, 5.0)
        ]

    elif mode == "joint":

        bounds = [
            (0.0, 5.0),
            (0.0, 5.0)
        ]

    else:

        raise ValueError(
            "Unknown fusion mode."
        )

    result = minimize(

        objective,

        x0=np.zeros(2),

        method="L-BFGS-B",

        bounds=bounds

    )

    if not result.success:

        raise RuntimeError(
            result.message
        )

    return {

        "mode": mode,

        "weights": result.x,

        "regularization": regularization,

        "calibration_loss": float(
            result.fun
        ),

        "calibration_records": len(indices)

    }

# Decode final combination probabilities
def decode_fusion(probabilities):

    indices = np.argmax(

        probabilities,

        axis=1

    )

    return PATTERNS[indices]

# Calculate marginal intent probabilities
def marginal_probabilities(probabilities):

    return probabilities @ PATTERNS
