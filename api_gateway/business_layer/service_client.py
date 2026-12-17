
import httpx

from urllib.parse import quote
from config import GatewayConfig as C


# Custom exception for microservice communication errors.
class ServiceError(Exception):
    pass


class ServiceClient:

    # ==========================================
    # 1. Initialize the Service Client
    # ==========================================

    def __init__(self, http):

        # Store the asynchronous HTTP client.
        self.http = http


    # ==========================================
    # 2. Send HTTP POST Requests
    # ==========================================

    async def post(self, url, **kwargs):

        try:

            # Send an asynchronous POST request
            # to the specified microservice.
            response = await self.http.post(
                url,
                **kwargs
            )

            # Raise an exception for unsuccessful
            # HTTP response status codes.
            response.raise_for_status()

            # Convert the JSON response into Python data.
            result = response.json()

            # Ensure the service returns a dictionary.
            if not isinstance(result, dict):

                raise ValueError(
                    'Invalid service response'
                )

            return result

        except (httpx.HTTPError, ValueError) as exc:

            # Convert HTTP and response validation errors
            # into a common microservice exception.
            raise ServiceError(
                'Microservice request failed: '
                + url.rsplit('/', 1)[-1]
            ) from exc


    # ==========================================
    # 3. Input Processing Layer
    # ==========================================

    async def process(
        self,
        context,
        prompt,
        files,
        spell=False,
        input_type='text'
    ):

        # Prepare multipart form data containing
        # the prompt and request information.
        parts = [

            ('text', (None, prompt)),

            ('session_id', (None, context.session_id)),

            ('auto_correct', (None, str(spell).lower())),

            ('input_type', (None, input_type))
        ]

        # Prepare uploaded files for transmission.
        # UploadFile provides a spooled file that
        # HTTPX can use for multipart requests.
        for f in files:

            # Move the file pointer to the beginning.
            await f.seek(0)

            # Include the filename, file object
            # and content type.
            parts.append(
                (
                    'files',
                    (
                        f.filename,
                        f.file,
                        f.content_type
                        or 'application/octet-stream'
                    )
                )
            )

        # Send the prompt and attachments
        # to the Input Processing Layer.
        return await self.post(

            C.INPUT_URL + '/process',

            files=parts,

            headers={
                'x-service-key': C.INPUT_KEY,
                'x-user-id': context.owner
            }
        )


    # ==========================================
    # 4. Intent Detection Layer
    # ==========================================

    async def predict(self, prompt):

        # Send the processed prompt
        # to the Intent Detection Layer.
        return await self.post(

            C.INTENT_URL + '/predict',

            json={
                'prompt': prompt
            }
        )


    # ==========================================
    # 5. Prompt Engineering Layer
    # ==========================================

    async def optimize(self, payload):

        # Send the prepared request containing
        # the prompt, selections and context.
        return await self.post(

            C.PE_URL + '/v1/engineer',

            json=payload,

            # Authenticate the Prompt Engineering request.
            headers={
                'X-API-Key': C.PE_KEY
            }
        )


    # ==========================================
    # 6. Retrieve Uploaded Attachments
    # ==========================================

    async def fetch_attachment(
        self,
        context,
        attachment_id
    ):

        # Import the maximum attachment extraction limit
        # defined by Context Manager V8.
        from context_manager_v8.extract import MAX_BYTES

        try:

            # Retrieve the attachment using the trusted
            # Input Processing service URL.
            #
            # URL encoding prevents the attachment ID
            # from being interpreted as URL separators.
            async with self.http.stream(

                'GET',

                C.INPUT_URL
                + '/attachments/'
                + quote(attachment_id, safe=''),

                headers={
                    'x-service-key': C.INPUT_KEY,
                    'x-user-id': context.owner,
                    'x-session-id': context.session_id
                }

            ) as response:

                # Check the HTTP response status.
                response.raise_for_status()

                # Create a mutable byte buffer.
                data = bytearray()

                # Read the attachment in chunks.
                async for chunk in response.aiter_bytes():

                    # Prevent the attachment from exceeding
                    # the Context Manager extraction limit.
                    if len(data) + len(chunk) > MAX_BYTES:

                        raise ValueError(
                            'Attachment exceeds V8 extraction limit'
                        )

                    # Add the received chunk to the buffer.
                    data.extend(chunk)

                # Return the complete attachment as bytes.
                return bytes(data)

        except httpx.HTTPError as exc:

            # Handle attachment retrieval failures.
            raise ServiceError(
                'Attachment unavailable from Input Processing'
            ) from exc
