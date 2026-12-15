class InputConfig:
    """Upload limits in MiB (1 MiB = 1024 * 1024 bytes)."""
    MAX_ATTACHMENTS = 5
    MAX_TOTAL_SIZE_MB = 200
    MAX_PROMPT_LENGTH = 24_000
    FILE_EXPIRY_HOURS = 24
    FILE_SIZE_LIMITS_MB = {
        'document': 50, 'presentation': 100, 'spreadsheet': 50,
        'structured_data': 10, 'image': 20, 'audio': 50, 'code': 10, 'text': 10, 'tabular': 50
    }
    MB = 1024 * 1024
