
from time import perf_counter, monotonic
import asyncio

from config import GatewayConfig as C


class Orchestrator:
    """
    Coordinates the processing layers and manages
    the lifecycle of a user request.
    """

    # ==========================================
    # 1. Initialize the Orchestrator
    # ==========================================

    def __init__(self, services, sessions, context_v8=None):

        # Communicates with the processing microservices.
        self.services = services

        # Creates and manages request sessions.
        self.sessions = sessions

        # Optional Context Manager V8.
        self.context_v8 = context_v8


    # ==========================================
    # 2. Measure Execution Time
    # ==========================================

    async def timed(self, context, name, operation):

        # Record the starting time.
        start = perf_counter()

        try:

            # Execute the asynchronous operation.
            return await operation

        finally:

            # Calculate execution time in milliseconds.
            context.timings[name] = round(
                (perf_counter() - start) * 1000,
                2
            )

            # Update the request activity timestamp.
            context.updated = monotonic()


    # ==========================================
    # 3. Prepare the Response
    # ==========================================

    def view(self, c):

        # Convert the current request context
        # into a response dictionary for the frontend.

        return dict(

            request_id=c.request_id,

            session_id=c.session_id,

            status=c.state,

            # Predicted output types.
            predicted_output_types=c.prediction.get(
                'intents', []
            ),

            # Output types prohibited by the user.
            detected_prohibitions=c.prediction.get(
                'detected_prohibitions', []
            ),

            # Original and spelling-corrected prompts.
            original_text=c.processed.get(
                'original_text', ''
            ),

            corrected_text=c.processed.get(
                'text', ''
            ),

            # Clarification question, if required.
            question=c.result.get('question', ''),

            # Execution time of each processing stage.
            timings_ms=c.timings,

            # Context selection status.
            context_status=c.context_decision.get(
                'status'
            ),

            # IDs of selected context sources.
            selected_source_ids=c.context_decision.get(
                'selected', []
            ),

            # Combine optimized prompts from routing groups.
            optimized_prompt='\n\n'.join(
                g['prompt']
                for g in c.result.get('routing_groups', [])
                if 'prompt' in g
            ),

            # Original base orchestrator status message.
            message=(
                'Prompt optimization completed. SDTC is not connected yet.'
                if c.state == 'ready_for_compression'
                else ''
            )
        )


    # ==========================================
    # 4. Start a New Request
    # ==========================================

    async def start(
        self,
        owner,
        session,
        prompt,
        files,
        spell,
        input_type,
        chat_id=''
    ):

        # Create a request context.
        c = self.sessions.create(
            owner,
            session,
            chat_id
        )

        # Mark the request as processing.
        c.state = 'processing'

        try:

            # Send the prompt and attachments
            # to the Input Processing Layer.
            c.processed = await self.timed(
                c,
                'input',
                self.services.process(
                    c,
                    prompt,
                    files,
                    spell,
                    input_type
                )
            )

            # Check whether a valid prompt is available.
            if not c.processed.get('text', '').strip():

                # Ask the user what to do with the files.
                c.state = 'clarify'

                c.result = {
                    'question':
                        'What would you like to do with the attached files?'
                }

            else:

                # Continue to Intent Detection.
                await self.detect(c)

            # Return the current request status.
            return self.view(c)

        except BaseException:

            # Mark unsuccessful requests as failed.
            c.state = 'failed'

            raise


    # ==========================================
    # 5. Intent Detection
    # ==========================================

    async def detect(self, c):

        # Send the processed prompt to
        # the Intent Detection Layer.
        c.prediction = await self.timed(
            c,
            'intent',
            self.services.predict(
                c.processed['text']
            )
        )

        # Wait for the user to confirm output types
        # and response styles.
        c.state = 'awaiting_selection'

        # Clear the previous result.
        c.result = {}


    # ==========================================
    # 6. Confirm User Selections
    # ==========================================

    async def confirm(
        self,
        c,
        types,
        styles,
        prompt_choice
    ):

        # Ensure the request is waiting for confirmation.
        if c.state != 'awaiting_selection':

            raise ValueError(
                'Request is not awaiting selection'
            )

        # Normalize output types and remove duplicates.
        types = list(
            dict.fromkeys(
                t.strip().lower()
                for t in types
            )
        )

        # Validate output types and response styles.
        if (
            not types
            or not set(types) <= C.TYPES
            or not styles
            or len(styles) > 10
            or any(
                not s.strip() or len(s) > 100
                for s in styles
            )
        ):

            raise ValueError(
                'Choose valid output types and styles'
            )

        # Validate the selected prompt version.
        if prompt_choice not in {
            'original',
            'corrected'
        }:

            raise ValueError(
                'Invalid prompt choice'
            )

        # Store the user's confirmed selections.
        c.selection = dict(
            selected_output_types=types,
            styles=styles
        )

        # Update the request state.
        c.state = 'optimizing'

        try:

            # Restore the original prompt if selected
            # instead of the corrected prompt.
            if (
                prompt_choice == 'original'
                and c.processed['text']
                    != c.processed['original_text']
            ):

                c.processed['text'] = (
                    c.processed['original_text']
                )

                # Recalculate intent using the original prompt.
                c.prediction = await self.timed(
                    c,
                    'intent_review',
                    self.services.predict(
                        c.processed['text']
                    )
                )

            # Continue to prompt optimization.
            return await self.optimize(c)

        except BaseException:

            # Allow the user to retry confirmation.
            c.state = 'awaiting_selection'

            raise


    # ==========================================
    # 7. Context Selection and Prompt Optimization
    # ==========================================

    async def optimize(self, c):

        # Retrieve attachment information.
        attachments = c.processed.get(
            'attachments', []
        )

        # Prepare the initial attachment context.
        context = {
            f'attachment_{i+1}': a
            for i, a in enumerate(attachments)
        }

        # Context Manager V8 operates as a gateway sidecar.
        # It passes selected context to Prompt Engineering
        # without changing the Prompt Engineering API.

        if self.context_v8 is not None:

            # Ingest available context and attachments.
            await self.timed(
                c,
                'context_ingestion',
                self.context_v8.ingest(
                    c,
                    self.services
                )
            )

            # Select relevant context in a separate thread
            # to avoid blocking the asynchronous event loop.
            decision = await self.timed(
                c,
                'context_selection',
                asyncio.to_thread(
                    self.context_v8.select,
                    c
                )
            )

            # Store the context selection decision.
            c.context_decision = decision

            # Ask for clarification if the required
            # context cannot be selected.
            if decision['status'] == 'clarify':

                c.state = 'clarify'

                c.result = {
                    'question': (
                        decision['reason']
                        + ' Please specify the source or ask a standalone question.'
                    )
                }

                return self.view(c)

            # Validate the context selection status.
            if decision['status'] not in {
                'selected',
                'independent'
            }:

                raise ValueError(
                    'Invalid context decision'
                )

            # Use stable source IDs as dictionary keys.
            # Only the selected context payload is included.
            context = {
                p['item_id']: p
                for p in decision['payload']
            }


        # Prepare the Prompt Engineering request.
        payload = dict(

            # Processed user prompt.
            prompt=c.processed['text'],

            # Confirmed output types and response styles.
            **c.selection,

            # Selected context.
            context=context,

            source_content='',

            # Predicted output types from Intent Detection.
            ml_output_types=[
                t.lower()
                for t in c.prediction.get('intents', [])
            ]
        )

        # Send the prepared request to
        # the Prompt Engineering Layer.
        c.result = await self.timed(
            c,
            'optimization',
            self.services.optimize(payload)
        )

        # Retrieve the optimization decision.
        action = c.result.get('action')

        # Convert the optimization decision
        # into the corresponding request state.
        c.state = {
            'ready': 'ready_for_compression',
            'clarify': 'clarify',
            'error': 'failed'
        }.get(action, 'failed')

        # Return the current result.
        return self.view(c)


    # ==========================================
    # 8. Handle User Clarification
    # ==========================================

    async def clarify(self, c, prompt, files):

        # Ensure clarification was requested.
        if c.state != 'clarify':

            raise ValueError(
                'Request is not awaiting clarification'
            )

        c.state = 'processing'

        # Preserve the previous processed input
        # in case clarification fails.
        previous = c.processed.copy()

        try:

            # Process the additional prompt and attachments.
            extra = await self.timed(
                c,
                'clarification_input',
                self.services.process(
                    c,
                    prompt,
                    files,
                    True
                )
            )

            # Combine the previous and additional prompts.
            combined = '\n'.join(
                filter(
                    None,
                    [
                        previous.get('text'),
                        extra.get('text')
                    ]
                )
            )

            # Validate the combined request limits.
            if (
                len(combined) > 24000
                or (
                    len(previous.get('attachments', []))
                    + len(extra.get('attachments', []))
                ) > 5
            ):

                raise ValueError(
                    'Combined request exceeds limits'
                )

            # Update the processed request.
            c.processed = dict(

                previous,

                text=combined,

                # Combine the original prompt versions.
                original_text="\n".join(
                    filter(
                        None,
                        [
                            previous.get("original_text"),
                            extra.get("original_text")
                        ]
                    )
                ),

                # Combine previous and new attachments.
                attachments=(
                    previous.get('attachments', [])
                    + extra.get('attachments', [])
                )
            )

            # Clear the previous context decision.
            c.context_decision = {}

            # Clarification may change the user's intent.
            # Run Intent Detection again.
            await self.detect(c)

            return self.view(c)

        except BaseException:

            # Restore the previous processed input
            # if clarification fails.
            c.processed = previous

            c.state = 'clarify'

            raise


    # ==========================================
    # 9. Record the Final Response
    # ==========================================

    def record_final_response(self, c, response):

        # Store the final response through Context Manager V8.
        # This method is intended to be called after
        # successful final answer generation.

        if self.context_v8 is not None:

            self.context_v8.record_final_response(
                c,
                response
            )
