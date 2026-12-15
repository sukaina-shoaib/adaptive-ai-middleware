import os

class GatewayConfig:
    INPUT_URL = os.getenv('INPUT_URL', 'http://127.0.0.1:8000')
    INTENT_URL = os.getenv('INTENT_URL', 'http://127.0.0.1:8001')
    PE_URL = os.getenv('PE_URL', 'http://127.0.0.1:8080')
    INPUT_KEY = os.getenv('ASKLY_SERVICE_KEY', 'local-demo-key')
    PE_KEY = os.getenv('PE_SERVICE_KEY', 'local-pe-key')
    MAX_BYTES = 200 * 1024**2
    TYPES = {'text', 'code', 'diagram', 'image', 'chart'}
