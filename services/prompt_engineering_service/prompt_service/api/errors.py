"""Translate known application failures into safe HTTP errors."""
from contextlib import contextmanager
import logging
import sqlite3
from fastapi import HTTPException
from prompt_service.core.conversation import RequestConflict
from prompt_service.infrastructure.database import StorageQuotaError

logger = logging.getLogger("fyp.api")

@contextmanager
def handle_service_errors(request):
    try:
        yield request.app.state.engine
    except HTTPException:
        raise
    except StorageQuotaError as exc:
        raise HTTPException(409, str(exc)) from None
    except PermissionError:
        raise HTTPException(404, 'Session not found') from None
    except ValueError as exc:
        # Only return known, fixed validation messages, never arbitrary details.
        safe_messages = {
            'User ID required', 'Exchange not found in this session',
            'Exchange is not active', 'Prompt cannot be empty',
            'Context and source content must be lists of text',
            'No clarification pending in this session',
            'Cancel the pending clarification before starting a new topic.',
            'Resolve or cancel the pending clarification before changing history selection',
            'Assistant response cannot be empty',
            'No matching request awaiting a final answer',
            'Choose new topic or explicit history, not both',
            'History IDs must be a list of exchange IDs',
            'Only completed exchanges can be referenced',
            'No completed exchanges in this session',
        }
        for name in ('output types', 'styles'):
            safe_messages.update({name + ' must be a nonempty list',
                                  'Unsupported ' + name, 'Duplicate ' + name})
        if str(exc) in safe_messages:
            raise HTTPException(422, str(exc)) from None
        logger.error('Unexpected value error trace=%s', request.state.trace_id)
        raise HTTPException(500, 'Internal service error') from None
    except RequestConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except sqlite3.OperationalError as exc:
        code = getattr(exc, 'sqlite_errorcode', None)
        if ((code is not None and (code & 255) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})
                or 'database is locked' in str(exc).lower()):
            raise HTTPException(503, 'Conversation storage is busy. Please retry.',
                                headers={'Retry-After': '2'}) from None
        logger.error('Storage failure trace=%s type=%s',
                     request.state.trace_id, type(exc).__name__)
        raise HTTPException(500, 'Internal storage error') from None
    except RuntimeError as exc:
        if str(exc).startswith('Previous request is awaiting'):
            raise HTTPException(409, str(exc)) from None
        raise HTTPException(503, 'Unable to process request') from None
    except Exception as exc:
        # No raw prompt, API key, SQL statement or model traceback in the response.
        logger.error('Service failure trace=%s type=%s',
                     request.state.trace_id, type(exc).__name__)
        raise HTTPException(500, 'Internal service error') from None

