import numpy as np

from intelligence_layer.config import LABELS

class ReasoningEngine:

    def __init__(self):

        # Shared thresholds for all modalities.
        # No intent-specific decision rules.

        self.add_threshold = 0.90

        self.remove_threshold = 0.90

        self.reference_threshold = 0.95

        self.object_threshold = 0.80

        self.reference_object_threshold = 0.90

        self.minimum_base_prohibition = 0.20

        self.maximum_reference_base_score = 0.80

    def strong_evidence(
        self,
        item,
        threshold,
        object_threshold
    ):

        return (

            item["intent_index"] is not None

            and item["object_agreement"]

            and item["action_score"] >= threshold

            and item["object_score"] >= object_threshold

        )

    def requested_support(
        self,
        evidence
    ):

        supported = set()

        for item in evidence:

            if item["role"] != "requested":

                continue

            if item["intent_index"] is None:

                continue

            if item["action_score"] >= (
                self.add_threshold
            ):

                supported.add(
                    item["intent_index"]
                )

        return supported

    def explicit_requested_objects(
        self,
        evidence
    ):

        return [

            item

            for item in evidence

            if (

                item["role"] == "requested"

                and item["structure"] in {

                    "direct_object",

                    "coordinated_object"

                }

                and self.strong_evidence(

                    item,

                    self.add_threshold,

                    self.object_threshold

                )

            )

        ]

    def prohibited_objects(
        self,
        base,
        evidence
    ):

        result = []

        for item in evidence:

            if item["role"] != "prohibited":

                continue

            if not self.strong_evidence(

                item,

                self.remove_threshold,

                self.object_threshold

            ):

                continue

            index = item["intent_index"]

            if item["structure"] == "negative_scope":

                # A subordinate negative scope may
                # describe an implementation restriction.
                # Require corroborating learned evidence.

                probability = (

                    base["state_probabilities"]

                    [index][2]

                )

                if probability < (

                    self.minimum_base_prohibition

                ):

                    continue

            result.append(item)

        return result

    def referenced_objects(
        self,
        evidence
    ):

        return [

            item

            for item in evidence

            if (

                item["role"] == "referenced"

                and item["structure"] in {

                    "embedded_action",

                    "completed_action"

                }

                and self.strong_evidence(

                    item,

                    self.reference_threshold,

                    self.reference_object_threshold

                )

            )

        ]

    def change(
        self,
        vector,
        index,
        value,
        reason,
        item,
        changes
    ):

        if vector[index] == value:

            return

        vector[index] = value

        changes.append({

            "operation": (

                "add"

                if value == 1

                else "remove"

            ),

            "intent": LABELS[index],

            "reason": reason,

            "evidence": item["text"],

            "structure": item["structure"],

            "action_score": item["action_score"],

            "object_score": item["object_score"]

        })

    def reconcile(
        self,
        base,
        evidence
    ):

        original = np.asarray(

            base["vector"],

            dtype=int

        )

        final = original.copy()

        changes = []

        abstentions = []

        requested = self.requested_support(
            evidence
        )

        requested_objects = (

            self.explicit_requested_objects(

                evidence

            )

        )

        prohibited_objects = (

            self.prohibited_objects(

                base,

                evidence

            )

        )

        referenced_objects = (

            self.referenced_objects(

                evidence

            )

        )

        prohibited = {

            item["intent_index"]

            for item in prohibited_objects

        }

        conflicts = requested & prohibited

        # Count distinct requested action-object
        # relationships, not repeated text fragments.

        deliverables = {

            (

                item["sentence"],

                item["action_id"],

                item["head_id"]

            )

            for item in evidence

            if (

                item["role"] == "requested"

                and item["structure"] in {

                    "direct_object",

                    "coordinated_object"

                }

            )

        }

        compositional_request = (

            len(deliverables) >= 2

        )

        # Add missing independent deliverables.

        if compositional_request:

            for item in requested_objects:

                index = item["intent_index"]

                if index in prohibited:

                    continue

                self.change(

                    final,

                    index,

                    1,

                    "Strong independent deliverable "

                    "with action-object agreement",

                    item,

                    changes

                )

        # Remove explicitly prohibited outputs.

        for item in prohibited_objects:

            index = item["intent_index"]

            if index in conflicts:

                abstentions.append({

                    "intent": LABELS[index],

                    "reason":

                        "Conflicting positive "

                        "and negative evidence"

                })

                continue

            self.change(

                final,

                index,

                0,

                "Negated output with learned "

                "modality agreement",

                item,

                changes

            )

        # Referenced content is weaker evidence
        # than an explicit prohibition.
        #
        # Suppression therefore requires a strong
        # alternative requested output and a base
        # prediction that is not too strong.

        for item in referenced_objects:

            index = item["intent_index"]

            if index in requested:

                continue

            if base["marginals"][index] >= (

                self.maximum_reference_base_score

            ):

                abstentions.append({

                    "intent": LABELS[index],

                    "reason":

                        "Original modality score "

                        "too strong for reference "

                        "suppression"

                })

                continue

            remaining_requested = {

                other

                for other in requested

                if (

                    other != index

                    and final[other] == 1

                )

            }

            if not remaining_requested:

                continue

            self.change(

                final,

                index,

                0,

                "Referenced action rather than "

                "independent requested output",

                item,

                changes

            )

        # Do not introduce an empty prediction
        # when the original model was non-empty.

        if (

            original.sum() > 0

            and final.sum() == 0

        ):

            abstentions.append({

                "intent": None,

                "reason":

                    "Correction would remove "

                    "all predicted intents"

            })

            final = original.copy()

            changes = []

        return {

            "vector": final.tolist(),

            "changes": changes,

            "abstentions": abstentions,

            "conflicts": [

                LABELS[index]

                for index in sorted(conflicts)

            ],

            "requested_support": [

                LABELS[index]

                for index in sorted(requested)

            ],

            "prohibited_support": [

                LABELS[index]

                for index in sorted(prohibited)

            ]

        }
