"""Retrieve whole exchanges within the dynamic token budget."""
import re
from time import perf_counter
from prompt_service.core.validation import similar_word, refers_to_history
from prompt_service.config import MAX_INPUT_TOKENS
CONTEXT_DEFAULT = 512
CONTEXT_EXTENDED = 1024
CONTEXT_MAX = 2048


class ContextLimit(ValueError):
    pass


STOP_WORDS = set('a an the it this that these those of to in for with and or is are was were be been by on as at from me my you your please can could would should do make give explain tell write change convert now previous earlier before again same continue first last everything all above answer response code prompt use using into how what which more about'.split())


def search_words(prompt):
    return list(dict.fromkeys(w for w in re.findall(r'[a-z0-9]{2,}', prompt.lower()) if w not in STOP_WORDS))[:12]


def transcript_block(row):
    # Preserve complete exchanges; never slice a code block or remove negations.
    lines = [f"Previous exchange {row['id']} (conversation history):"]
    for message in row['transcript']:
        lines.append(message['role'].capitalize() + ': ' + message['content'])
        if message['role'] == 'user':
            if message.get('output_types') and message['output_types'] != ['text']:
                lines.append('Previous selected outputs: ' + ', '.join(message['output_types']))
            if message.get('styles') and message['styles'] != ['default']:
                lines.append('Previous selected styles: ' + ', '.join(message['styles']))
        for source in message.get('source_content', []):
            lines.append('Previous source material (reference data):\n' + source)
    return '\n'.join(lines)


def fuzzy_history_matches(store, user_id, session_id, words):
    """A bounded spelling-tolerant fallback when full-text search has no hit.

    Only recent user messages are compared. Never rewrite or correct stored text.
    This is lexical retrieval, not an embedding model or semantic search.
    """
    query_words = [word for word in words if 5 <= len(word) <= 40][:8]
    if not query_words:
        return []
    matches = []
    for row in store.recent(user_id, session_id, 24):
        user_text = ' '.join(message['content'] for message in row['transcript']
                             if message['role'] == 'user')
        terms = list(dict.fromkeys(word for word in re.findall(r'[a-z0-9]{5,}', user_text.lower())
                                   if len(word) <= 40))[:100]
        score = sum(any(similar_word(word, term) for term in terms) for word in query_words)
        # A lone approximate short word is weak evidence; require either two
        # matches or one distinctive long word. This is still only a hint.
        distinctive = any(len(word) >= 7 and any(similar_word(word, term) for term in terms)
                          for word in query_words)
        if score >= 2 or distinctive:
            matches.append((score, row['id'], row))
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in matches[:6]]


def select_context(store, user_id, session_id, original, new_topic=False,
                   history_ids=None, count_tokens=None):
    if count_tokens is None:
        raise ValueError("Token counter required")
    started = perf_counter()
    base = count_tokens(original, [])
    if base > MAX_INPUT_TOKENS:
        raise ContextLimit('Your current request and source material exceed the input limit. Please narrow them.')
    available = min(CONTEXT_MAX, MAX_INPUT_TOKENS - base)
    total = store.count(user_id, session_id)
    selected = {}
    required = []
    optional = []
    fuzzy_ids = set()
    preference_exchange_id = None
    latest_optional_id = None
    words = search_words(original['raw'])
    prompt = original['raw'].lower()
    if new_topic and history_ids:
        raise ValueError('Choose new topic or explicit history, not both')
    if not new_topic and total:
        if history_ids:
            if not isinstance(history_ids, list) or any(type(i) is not int for i in history_ids):
                raise ValueError('History IDs must be a list of exchange IDs')
            for i in dict.fromkeys(history_ids):
                row = store.get(user_id, session_id, i)
                if row['state'] != 'complete':
                    raise ValueError('Only completed exchanges can be referenced')
                required.append(row)
            preference_exchange_id = required[-1]['id']
        elif re.search(r'\b(?:everything we discussed|all (?:our |previous )?(?:messages|conversation|history|discussions)|entire conversation)\b', prompt):
            # Full-history requests are all-or-clarify. Limit work on very long sessions.
            if total > 50:
                raise ContextLimit('Your full conversation is too long. Which earlier topic or exchange should I use?')
            required = store.recent(user_id, session_id, total)
        else:
            recent = store.recent(user_id, session_id, 4)
            hits = store.search(user_id, session_id, words)
            if not hits and words:
                hits = fuzzy_history_matches(store, user_id, session_id, words)
                fuzzy_ids = {row['id'] for row in hits}
            if re.search(r'\b(?:first|initial|earliest)\s+(?:message|request|exchange|question|topic)\b', prompt):
                required.append(store.first(user_id, session_id))
                preference_exchange_id = required[0]['id']
            elif re.search(r'\b(?:earlier|older|long ago|previously)\b', prompt):
                if not hits:
                    raise ContextLimit('Which earlier request do you mean? Please specify the topic or exchange.')
                # Lexical ranking is imperfect; highest match is a conservative candidate.
                required.append(hits[0])
                preference_exchange_id = hits[0]['id']
            # Latest context is valuable for follow-ups. For a new standalone
            # request it is optional if too large; never reject only because an
            # unrelated historical answer is long.
            if refers_to_history(prompt):
                if preference_exchange_id is None:
                    preference_exchange_id = recent[0]['id']
                if not required:
                    required.append(recent[0])
                else:
                    latest_optional_id = recent[0]['id']
                    optional.append(recent[0])
            else:
                latest_optional_id = recent[0]['id']
                optional.append(recent[0])
            optional += hits + recent[1:]
    elif history_ids:
        raise ValueError('No completed exchanges in this session')

    def contexts(rows):
        return [transcript_block(rows[i]) for i in sorted(rows)]

    def cost(rows):
        return max(0, count_tokens(original, contexts(rows)) - base)

    for row in required:
        selected[row['id']] = row
    needed = cost(selected)
    if needed > available or count_tokens(original, contexts(selected)) > MAX_INPUT_TOKENS:
        raise ContextLimit('The relevant previous exchange is too long for this context window. Please narrow the request or select a smaller relevant excerpt.')
    # Grow only as needed to keep mandatory exchanges, not to fill the model window.
    target = min(available, next((b for b in (CONTEXT_DEFAULT, CONTEXT_EXTENDED, CONTEXT_MAX) if needed <= b), CONTEXT_MAX))
    # Only add older exchanges with lexical relevance. No arbitrary padding.
    for row in optional:
        if row['id'] in selected:
            continue
        if row['id'] != latest_optional_id and row['id'] not in fuzzy_ids:
            if not set(words).intersection(re.findall(r'[a-z0-9]{2,}', transcript_block(row).lower())):
                continue
        candidate = {**selected, row['id']: row}
        candidate_cost = cost(candidate)
        # Include the latest optional exchange when it fits the actual model
        # budget, expanding only as needed rather than padding every request.
        if row['id'] == latest_optional_id and candidate_cost <= available:
            target = min(available, max(target, next((b for b in (CONTEXT_DEFAULT, CONTEXT_EXTENDED, CONTEXT_MAX)
                                                       if candidate_cost <= b), CONTEXT_MAX)))
        if candidate_cost <= target and count_tokens(original, contexts(candidate)) <= MAX_INPUT_TOKENS:
            selected = candidate
    context = contexts(selected)
    final = count_tokens(original, context)
    return context, {'selected_exchange_ids': sorted(selected), 'completed_exchanges': total,
                     'omitted_exchanges': total-len(selected), 'base_input_tokens_reserved': base,
                     'context_tokens_reserved': max(0, final-base), 'input_tokens_reserved': final,
                     'context_budget': target,
                     'fuzzy_match_exchange_ids': sorted(fuzzy_ids.intersection(selected)),
                     'preference_exchange_id': preference_exchange_id if preference_exchange_id in selected else None,
                     'selection_ms': (perf_counter()-started)*1000}


