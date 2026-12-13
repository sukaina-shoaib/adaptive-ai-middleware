import numpy as np

from scipy.special import softmax

from .config import LABELS

# Original V39 combination ordering
PATTERNS = (
    (
        np.arange(32)[:, None]
        >> np.arange(5)
    ) & 1
).astype(int)

def combination_probabilities(probabilities):

    probabilities = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7
    )

    positive = np.log(probabilities)

    negative = np.log1p(-probabilities)

    scores = (
        positive @ PATTERNS.T
        + negative @ (1 - PATTERNS).T
    )

    return softmax(scores, axis=1)

def decode_predictions(probabilities):

    indices = np.argmax(
        probabilities,
        axis=1
    )

    return PATTERNS[indices]

def get_intent_names(vector):

    intents = []

    for index, value in enumerate(vector):

        if value == 1:
            intents.append(LABELS[index])

    return intents
