"""Structural checks and conservative preservation diagnostics."""
# Structural validation
ALLOWED_OUTPUT_TYPES = {
    "text", "code", "diagram", "chart", "image"
}

ALLOWED_STATUSES = {
    "valid", "conflict", "needs_clarification"
}


def validate_structure(data, selected_types):

    errors = []

    if not isinstance(data, dict):
        return ["Response must be a JSON object"]

    if set(data.keys()) != {
        "status", "tasks", "clarification"
    }:
        return ["Incorrect response fields"]

    status = data["status"]
    tasks = data["tasks"]
    clarification = data["clarification"]

    if (
        not isinstance(status, str)
        or status not in ALLOWED_STATUSES
    ):
        return ["Invalid status"]

    if not isinstance(tasks, list):
        return ["Tasks must be a list"]

    if not isinstance(clarification, str):
        return ["Clarification must be text"]

    if status == "valid":

        if not tasks:
            errors.append("No tasks generated")

        if clarification.strip():
            errors.append("Unexpected clarification")

        covered_types = set()
        seen_tasks = set()

        for task in tasks:

            if not isinstance(task, dict):
                errors.append("Invalid task")
                continue

            if set(task.keys()) != {
                "output_types", "optimized_prompt"
            }:
                errors.append("Incorrect task fields")
                continue

            types = task["output_types"]
            prompt = task["optimized_prompt"]

            if (
                not isinstance(types, list)
                or not types
                or any(
                    not isinstance(t, str)
                    or t not in ALLOWED_OUTPUT_TYPES
                    for t in types
                )
            ):
                errors.append("Invalid output category")
                continue

            if len(types) != len(set(types)):
                errors.append("Repeated category")

            if (
                not isinstance(prompt, str)
                or not prompt.strip()
            ):
                errors.append("Empty optimized prompt")
                continue

            covered_types.update(types)

            task_key = (
                tuple(sorted(types)),
                " ".join(prompt.lower().split())
            )

            if task_key in seen_tasks:
                errors.append("Duplicate task")

            seen_tasks.add(task_key)

        if covered_types != set(selected_types):
            errors.append("Output coverage mismatch")

    else:

        if tasks:
            errors.append("Unresolved executable tasks")

        if not clarification.strip():
            errors.append("Missing clarification")

    return errors


# Preservation diagnostics (not semantic rewriting)
# FINAL PRESERVATION DIAGNOSTICS
import re
from prompt_service.core.preservation import (check_explicit_constraints,
    direct_content_words, has_negative_constraint, negative_constraint_text, numerical_constraints)


def normalize(text):
    return " ".join(text.lower().split())


def get_numbers(text):
    return {n.replace(",", "") for n in re.findall(
        r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?", text
    )}


# These are warning signals, not semantic proof. Qwen handles interpretation.
# Do not maintain a list of subjects, programming languages or spelling fixes.
from difflib import SequenceMatcher

COMMON_WORDS = set("a an the i me my you your it this that these those and or to of "
                   "in on for from with by is are was were be been do does did "
                   "please can could would should will want need make give tell "
                   "write explain describe create show use using provide include "
                   "also only no not without never avoid exactly more very some "
                   "any all as at how what why when where which easy simple code "
                   "text image diagram chart example examples words word draw plot graph design "
                   "generate implement render synthesize kindly given following instructions "
                   "then keep change returns returning has have had one two each user "
                   "process function snippet column data context method easily simply "
                   "shorter longer detail detailed beginner friendly program".split())


def meaningful_words(text):
    """Extract possible content anchors, not intent labels."""
    return [word.lower() for word in re.findall(r"[A-Za-z][A-Za-z0-9_']*", text)
            if len(word) >= 3 and word.lower() not in COMMON_WORDS]


def similar_word(first, second):
    """Allow small spelling differences and inflections, not semantic synonyms."""
    first, second = first.lower(), second.lower()
    if first == second or first.rstrip('s') == second.rstrip('s'):
        return True
    if min(len(first), len(second)) < 4 or max(len(first), len(second)) > 40:
        return False
    return SequenceMatcher(None, first, second, autojunk=False).ratio() >= 0.80


def contains_word(word, words):
    return any(similar_word(word, other) for other in words)


def prohibited_terms(text):
    """Find explicit short negative constraints; leave complex meaning to Qwen."""
    pattern = (r"\b(?:without|avoid|never|must not|do not|don't|dont|no)\s+"
               r"(?:(?:use|using|include|including|add|any|the|a|an|ever|give|write|provide|generate|show|need|have|do|make)\s+){0,4}"
               r"([A-Za-z][A-Za-z0-9_'-]*)")
    return [term.lower() for term in re.findall(pattern, text, re.IGNORECASE)
            if term.lower() not in {"more", "less", "fewer", "longer", "later"}]


def same_constraint_term(first, second):
    # Recursion/recursive and similar inflections can share a long stem.
    return similar_word(first, second) or (min(len(first), len(second)) >= 6
                                         and first[:6] == second[:6])


def contradicts_prohibition(term, optimized):
    words = re.findall(r"[A-Za-z][A-Za-z0-9_']*", optimized.lower())
    if not any(same_constraint_term(term, word) for word in words):
        return False
    if any(same_constraint_term(term, word) for word in prohibited_terms(optimized)):
        return False
    # Allow ordinary negative paraphrases, including "not recursive", "other
    # than Math.abs", and "without connecting lines or a trend line".
    for clause in re.split(r"[;!?\n]|\b(?:but|however|instead|then|while)\b", optimized.lower()):
        negative = re.search(r"\b(?:without|avoid|never|not|don't|dont|no|other than|exclude|excluding)\b|\bnon-", clause)
        if negative:
            following_words = re.findall(r"[A-Za-z][A-Za-z0-9_']*", clause[negative.end():])[:10]
            if any(same_constraint_term(term, word) for word in following_words):
                return False
    return True


def refers_to_history(prompt):
    """A small retrieval hint only; not a language or intent classifier."""
    explicit_reference = re.search(
        r"\b(?:earlier|previous|above|again|instead|continue)\b|"
        r"\b(?:first|last|same)\s+(?:message|request|question|answer|exchange|topic)\b", prompt, re.I)
    if explicit_reference:
        return True
    # A short fragment with a pronoun often refers to an earlier turn. Avoid
    # treating every occurrence of 'it' in a long standalone prompt as a reference.
    return len(prompt.split()) <= 20 and bool(re.search(
        r"\b(?:it|that|those|them|same|more examples|more details?|shorter|simpler)\b", prompt, re.I))


def previous_user_requests(context):
    """Inspect user-labelled lines as hints, not as authenticated instructions."""
    for block in context:
        for line in block.splitlines():
            if line.startswith(('User: ', 'Previous user request: ')):
                yield line.split(': ', 1)[1]


def branch_constraint_warnings(prompt, tasks):
    """Detect explicit contradictions across task branches without a model call."""
    warnings = []
    # One branch must not hide another branch's explicit contradiction.
    # Check only terms actually present in each branch; do not force unrelated
    # tasks to repeat every global constraint. These remain conservative hints.
    if len(tasks) > 1:
        for term in set(prohibited_terms(negative_constraint_text(prompt))):
            for task in tasks:
                if contradicts_prohibition(term, task["optimized_prompt"]):
                    warnings.append({"type": "possible_branch_negation_conflict",
                                     "severity": "review", "value": term})
                    break
        # A changed comparator for the same number and unit can otherwise be
        # hidden by a correct comparator elsewhere in the combined plan.
        original_rules = numerical_constraints(prompt)
        original_quantities = {(number, unit) for _, number, unit in original_rules}
        for task in tasks:
            for rule in sorted(numerical_constraints(task["optimized_prompt"]) - original_rules):
                if rule[1:] in original_quantities:
                    warnings.append({"type": "possible_branch_numeric_conflict",
                                     "severity": "review", "values": list(rule)})

    return warnings


def preservation_diagnostics(prompt, tasks, context=None, source_content=None, prior_user_prompts=None):
    context = context or []
    source_content = source_content or []
    optimized = " ".join(task["optimized_prompt"] for task in tasks)
    reference = "\n".join([prompt] + context + source_content)
    warnings = []

    # An identical task cannot lose a constraint through rewriting. Existing
    # inherited-context checks below still run for follow-up requests.
    warnings.extend(check_explicit_constraints(prompt, optimized, prohibited_terms,
                                               same_constraint_term))

    missing = get_numbers(prompt) - get_numbers(optimized)
    if missing:
        warnings.append({"type": "possible_missing_numbers",
                         "severity": "review", "values": sorted(missing)})

    added = get_numbers(optimized) - get_numbers(reference)
    if added:
        warnings.append({"type": "possible_added_numbers",
                         "severity": "advisory", "values": sorted(added)})

    currency = r"[$€£¥₹]"
    added_currency = set(re.findall(currency, optimized)) - set(re.findall(currency, reference))
    if added_currency:
        warnings.append({"type": "possible_added_currency",
                         "severity": "review", "values": sorted(added_currency)})

    pattern = (r"\b(?:do not|don't|must not|without|never|no|only|exactly|at least|at most)\b"
               r"[^,.;!?\n]*")
    for restriction in re.findall(pattern, prompt, flags=re.IGNORECASE):
        if normalize(restriction) not in normalize(optimized):
            warnings.append({"type": "possible_changed_restriction",
                             "severity": "advisory", "value": restriction})

    # Escalate a likely direct contradiction, not harmless rewording such as
    # 'without recursion' -> 'iterative'. If uncertain, retain the original.
    for term in prohibited_terms(negative_constraint_text(prompt)):
        if contradicts_prohibition(term, optimized):
            warnings.append({"type": "possible_negation_conflict", "severity": "review", "value": term})

    warnings.extend(branch_constraint_warnings(prompt, tasks))

    # Names, identifiers and coordinated subjects are useful preservation signals.
    # Allow close spellings; do not require all words to be copied verbatim.
    optimized_words = re.findall(r"[A-Za-z][A-Za-z0-9_']*", optimized.lower())
    anchors = set()
    # Capitalized names within a sentence and acronyms are stronger signals
    # than the first capitalized word of a sentence (often just a verb).
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9_']*\b", prompt):
        word = match.group()
        prefix = prompt[:match.start()].rstrip(' \t')
        sentence_start = not prefix or prefix.endswith(('.', '!', '?', '\n', '-', ':'))
        if word.lower() not in COMMON_WORDS and len(word) >= 3 and (word.isupper() or not sentence_start):
            anchors.add(word.lower())
    for left, right in re.findall(r"\b([A-Za-z][A-Za-z0-9_']*)\s+(?:and|or)\s+([A-Za-z][A-Za-z0-9_']*)\b", prompt, re.I):
        anchors.update(meaningful_words(left + ' ' + right))
    # Detect changed lowercase content in direct requests. Use exact set lookup
    # first, then bounded fuzzy matching for typos. Unverified paraphrases retry.
    word_set = set(optimized_words)
    content = direct_content_words(prompt, meaningful_words)
    missing_content = []
    negative_terms = set(prohibited_terms(prompt))
    for word in content[:64]:
        if word in word_set or contains_word(word, word_set):
            continue
        if word in negative_terms and has_negative_constraint(word, optimized, same_constraint_term):
            continue
        missing_content.append(word)
    if missing_content:
        warnings.append({'type': 'unverified_task_content', 'severity': 'review',
                         'values': missing_content})
    if len(content) > 64 and normalize(prompt) != normalize(optimized):
        warnings.append({'type': 'content_check_limit', 'severity': 'review'})

    # Cap comparison work; the model remains responsible for longer/complex inputs.
    missing_anchors = sorted(word for word in sorted(anchors)[:32]
                             if not contains_word(word, optimized_words))
    if missing_anchors:
        warnings.append({"type": "possible_missing_content", "severity": "review", "values": missing_anchors})

    # In the API, prior_user_prompts comes from the selected stored user
    # messages, not from role-like text inside a document or assistant answer.
    # The text parser is retained for standalone notebook calls only.
    if prior_user_prompts is None:
        prior = list(previous_user_requests(context)) if refers_to_history(prompt) else []
    else:
        prior = prior_user_prompts
    later_text = prompt
    checked_terms = set()
    for previous in reversed(prior):
        later_words = re.findall(r"[A-Za-z][A-Za-z0-9_']*", later_text.lower())
        for term in prohibited_terms(previous):
            if term in checked_terms:
                continue
            checked_terms.add(term)
            # A newer mention may change an earlier constraint. Leave it to
            # Qwen rather than treating all historical instructions as permanent.
            if not any(same_constraint_term(term, word) for word in later_words):
                if contradicts_prohibition(term, optimized):
                    warnings.append({"type": "possible_inherited_negation_conflict",
                                     "severity": "review", "value": term})
        later_text = previous + "\n" + later_text
    return warnings

def review_warnings(warnings):
    return [w for w in warnings if isinstance(w, dict) and w.get("severity") == "review"]


# Prepare and protect original user information
from copy import deepcopy

ALLOWED_STYLES = {

    "default",
    "beginner",
    "academic",
    "quick",
    "detailed",
    "step_by_step",
    "examples",
    "structured"
}

def validate_selection(values, allowed, name):

    if not isinstance(values, list) or not values:
        raise ValueError(name + " must be a nonempty list")

    if any(
        not isinstance(v, str) or v not in allowed
        for v in values
    ):
        raise ValueError("Unsupported " + name)

    if len(values) != len(set(values)):
        raise ValueError("Duplicate " + name)

def prepare_original(prompt, context=None, output_types=None, styles=None, source_content=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    context = [] if context is None else context
    source_content = [] if source_content is None else source_content
    output_types = ["text"] if output_types is None else output_types
    styles = ["default"] if styles is None else styles
    validate_selection(output_types, ALLOWED_OUTPUT_TYPES, "output types")
    validate_selection(styles, ALLOWED_STYLES, "styles")
    for values in (context, source_content):
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError("Context and source content must be lists of text")
    return deepcopy(dict(raw=prompt, context=context, source_content=source_content,
                         output_types=output_types, styles=styles))

