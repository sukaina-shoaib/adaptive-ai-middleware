import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss
)

from intelligence_layer.config import LABELS


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    # Only evaluate exact match on fully known targets
    known = np.all(actual != -1, axis=1)

    y_true = actual[known]
    y_pred = predicted[known]

    correct = np.all(y_true == y_pred, axis=1)

    return {
        "total_records": len(actual),
        "evaluated_records": len(y_true),
        "excluded_records": int(np.sum(~known)),
        "correct_predictions": int(np.sum(correct)),
        "incorrect_predictions": int(np.sum(~correct)),

        "exact_match_accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "micro_f1": float(
            f1_score(
                y_true, y_pred,
                average="micro",
                zero_division=0
            )
        ),

        "hamming_loss": float(
            hamming_loss(y_true, y_pred)
        )
    }


def calculate_label_metrics(actual, predicted):

    results = {}

    for column, label in enumerate(LABELS):

        known = actual[:, column] != -1

        y_true = actual[known, column]
        y_pred = predicted[known, column]

        results[label] = {
            "support": int(np.sum(y_true == 1)),

            "precision": float(
                precision_score(
                    y_true, y_pred,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true, y_pred,
                    zero_division=0
                )
            ),

            "f1": float(
                f1_score(
                    y_true, y_pred,
                    zero_division=0
                )
            )
        }

    return results


def calculate_intent_type_accuracy(actual, predicted):

    known = np.all(actual != -1, axis=1)

    actual = actual[known]
    predicted = predicted[known]

    counts = np.sum(actual == 1, axis=1)

    results = {}

    for name, mask in [
        ("single_intent", counts == 1),
        ("multi_intent", counts > 1)
    ]:

        if np.any(mask):

            correct = np.all(
                actual[mask] == predicted[mask],
                axis=1
            )

            results[name] = {
                "records": int(np.sum(mask)),
                "accuracy": float(np.mean(correct))
            }

        else:

            results[name] = {
                "records": 0,
                "accuracy": None
            }

    return results


def calculate_prohibition_metrics(
    actual,
    predicted,
    prohibited
):

    # Identify known positive prohibitions
    positive = prohibited == 1

    # Detect whether a prohibited intent was predicted
    violations = positive & (predicted == 1)

    negative_prompts = np.any(
        positive,
        axis=1
    )

    violated_prompts = np.any(
        violations,
        axis=1
    )

    total = int(np.sum(negative_prompts))
    violated = int(np.sum(violated_prompts))

    known = (
        negative_prompts
        & np.all(actual != -1, axis=1)
    )

    exact_accuracy = None

    if np.any(known):

        exact_accuracy = float(
            np.mean(
                np.all(
                    actual[known] == predicted[known],
                    axis=1
                )
            )
        )

    return {
        "prompts_with_known_prohibitions": total,

        "positive_prohibition_annotations": int(
            np.sum(positive)
        ),

        "prompts_with_violations": violated,

        "prohibited_labels_predicted": int(
            np.sum(violations)
        ),

        "violation_rate": (
            violated / total if total else None
        ),

        "prohibition_compliance_rate": (
            (total - violated) / total
            if total else None
        ),

        "exact_match_on_negative_prompts": exact_accuracy
    }
