import numpy as np

from sklearn.linear_model import LogisticRegression

def train_calibrators(scores, targets):

    calibrators = []

    for column in range(targets.shape[1]):

        # Ignore unknown annotations
        known = targets[:, column] != -1

        x = scores[known, column].reshape(-1, 1)
        y = targets[known, column]

        if len(np.unique(y)) == 2:

            model = LogisticRegression(
                C=1.0,
                max_iter=1000
            )

            model.fit(x, y)

            calibrators.append(model)

        else:

            # Use the observed prior when calibration
            # contains fewer than two classes
            probability = float(y.mean()) if len(y) else 0.5

            calibrators.append(probability)

    return calibrators

def calibrate_probabilities(calibrators, scores):

    probabilities = np.zeros(
        scores.shape,
        dtype=np.float64
    )

    for column, model in enumerate(calibrators):

        if isinstance(model, LogisticRegression):

            x = scores[:, column].reshape(-1, 1)

            probabilities[:, column] = (
                model.predict_proba(x)[:, 1]
            )

        else:

            probabilities[:, column] = model

    return np.clip(probabilities, 1e-7, 1 - 1e-7)
