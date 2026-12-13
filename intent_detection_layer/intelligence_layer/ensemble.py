import numpy as np

from scipy.special import softmax

from .expert_models import predict_experts

from .trained_model.final_v39.intent_detector import (
    features,
    composed_probability
)

def combine_experts(expert_probabilities, bundle):

    # Calculate average expert probabilities
    average = expert_probabilities.mean(axis=1)

    log_probabilities = np.log(
        np.maximum(average, 1e-10)
    )

    # Calculate learned fusion features
    fusion_features = features(
        expert_probabilities,
        bundle["joint_kind"]
    )

    # Apply trained fusion coefficients
    correction = (
        fusion_features @ bundle["joint_beta"]
    )

    scores = log_probabilities + correction

    return softmax(scores, axis=1)

def final_prediction_probabilities(
    prompts,
    representations,
    bundle
):

    expert_probabilities = predict_experts(
        prompts,
        representations,
        bundle
    )

    ensemble_probabilities = combine_experts(
        expert_probabilities,
        bundle
    )

    compositional_probabilities = composed_probability(
        prompts,
        representations,
        bundle["composed"]
    )

    weight = float(bundle["blend"])

    assert np.isclose(weight, 0.20)

    final_probabilities = (
        (1 - weight) * ensemble_probabilities
        + weight * compositional_probabilities
    )

    return final_probabilities
