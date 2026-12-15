class SpeechProcessor:
    """Accept a transcript from the frontend speech recognition adapter."""
    def prepare(self, transcript):
        if not transcript.strip():
            raise ValueError('Voice transcript is empty.')
        return transcript
