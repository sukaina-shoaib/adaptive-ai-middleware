import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["STANZA_ORT_ARENA"] = "0"

import time
import threading

from intelligence_layer.config import LABELS

from intelligence_layer.predict_v41 import (
    IntentPredictorV41
)

from .dependency_analyzer import (
    DependencyAnalyzer
)

from .semantic_roles import (
    SemanticRoleExtractor
)

from .evidence_classifier import (
    EvidenceClassifier
)

from .reasoning_engine import (
    ReasoningEngine
)

MAX_EVIDENCE_ITEMS = 24

class HybridIntentPredictor:

    def __init__(self):

        print(
            "Initializing V42 hybrid predictor..."
        )

        self.model = IntentPredictorV41()

        self.analyzer = DependencyAnalyzer()

        self.extractor = SemanticRoleExtractor()

        self.classifier = EvidenceClassifier(
            self.model
        )

        self.reasoner = ReasoningEngine()

        self.lock = threading.Lock()

        self.closed = False

        print(
            "V42 initialization completed."
        )

    def get_intents(self, vector):

        return [

            label

            for label, value in zip(

                LABELS,

                vector

            )

            if value == 1

        ]

    def predict(self, prompt):

        if self.closed:

            raise RuntimeError(
                "Predictor is closed."
            )

        if (

            not isinstance(prompt, str)

            or not prompt.strip()

        ):

            raise ValueError(
                "Prompt must be a non-empty string."
            )

        with self.lock:

            return self._predict(prompt)

    def _predict(self, prompt):

        start = time.perf_counter()

        timings = {}

        # Step 1: Original V41 prediction.

        stage_start = time.perf_counter()

        base = self.classifier.classify(
            [prompt]
        )[0]

        timings["v41"] = (

            time.perf_counter()

            - stage_start

        )

        final_vector = list(
            base["vector"]
        )

        evidence = []

        dependencies = []

        changes = []

        abstentions = []

        conflicts = []

        requested_support = []

        prohibited_support = []

        parser_error = None

        fallback_reason = None

        failed_stage = None

        try:

            # Step 2: Learned grammatical parsing.

            failed_stage = "dependency_parser"

            stage_start = time.perf_counter()

            analysis = self.analyzer.analyze(
                prompt
            )

            dependencies = analysis[
                "dependencies"
            ]

            timings["parser"] = (

                time.perf_counter()

                - stage_start

            )

            # Step 3: General linguistic rules.

            failed_stage = "semantic_roles"

            stage_start = time.perf_counter()

            structural_evidence = (

                self.extractor.extract(

                    analysis["trees"]

                )

            )

            timings["role_extraction"] = (

                time.perf_counter()

                - stage_start

            )

            if not structural_evidence:

                fallback_reason = (

                    "No actionable grammatical "

                    "evidence"

                )

            elif len(structural_evidence) > (

                MAX_EVIDENCE_ITEMS

            ):

                fallback_reason = (

                    "Evidence limit exceeded"

                )

            else:

                # Step 4: Learned classification
                # of grammatical evidence.

                failed_stage = "evidence_classifier"

                stage_start = time.perf_counter()

                evidence = (

                    self.classifier.classify_evidence(

                        structural_evidence

                    )

                )

                timings["evidence_classification"] = (

                    time.perf_counter()

                    - stage_start

                )

                # Step 5: Conservative reasoning.

                failed_stage = "reasoning"

                stage_start = time.perf_counter()

                decision = self.reasoner.reconcile(

                    base,

                    evidence

                )

                final_vector = decision["vector"]

                changes = decision["changes"]

                abstentions = decision["abstentions"]

                conflicts = decision["conflicts"]

                requested_support = (

                    decision["requested_support"]

                )

                prohibited_support = (

                    decision["prohibited_support"]

                )

                timings["reasoning"] = (

                    time.perf_counter()

                    - stage_start

                )

            failed_stage = None

        except Exception as error:

            parser_error = (

                f"{failed_stage}: "

                f"{type(error).__name__}: "

                f"{error}"

            )

            final_vector = list(base["vector"])

            changes = []

            fallback_reason = (

                "Linguistic processing failed"

            )

        timings["total"] = (

            time.perf_counter()

            - start

        )

        intents = self.get_intents(
            final_vector
        )

        return {

            "prompt": prompt,

            "model": "V42_ONNX_linguistic",

            "intents": intents,

            "target_vector": final_vector,

            "v41_vector": base["vector"],

            "v41_marginals": base["marginals"],

            "state_probabilities":

                base["state_probabilities"],

            "changed": (

                final_vector != base["vector"]

            ),

            "changes": changes,

            "evidence": evidence,

            "dependencies": dependencies,

            "abstentions": abstentions,

            "conflicting_intents": conflicts,

            "requested_support": requested_support,

            "prohibited_support": prohibited_support,

            "parser_error": parser_error,

            "failed_stage": failed_stage,

            "fallback_reason": fallback_reason,

            "timings": timings,

            "status": (

                "success"

                if intents

                else "clarification_required"

            )

        }

    def close(self):

        with self.lock:

            if self.closed:

                return

            self.closed = True

            self.classifier = None

            self.model = None

            self.analyzer = None

            self.extractor = None

            self.reasoner = None
