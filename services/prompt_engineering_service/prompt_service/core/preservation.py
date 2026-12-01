"""Small, conservative checks. These are not a semantic-equivalence model."""
import re


# A small grammar for common numerical constraints, not a list of topics.
NUMBER_RULE = re.compile(
    r"\b(exactly|at least|at most|no more than|no fewer than|"
    r"minimum(?: of)?|maximum(?: of)?|more than|less than|fewer than|"
    r"not more than|not less than|up to|over|under)\s+"
    r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*([a-zA-Z]+|%)?", re.I)
OPERATORS = {
    'exactly': 'equal', 'at least': 'minimum', 'no fewer than': 'minimum',
    'not less than': 'minimum', 'minimum': 'minimum', 'minimum of': 'minimum',
    'at most': 'maximum', 'no more than': 'maximum', 'not more than': 'maximum',
    'maximum': 'maximum', 'maximum of': 'maximum', 'up to': 'maximum',
    'more than': 'greater', 'over': 'greater', 'less than': 'less',
    'fewer than': 'less', 'under': 'less',
}


def numerical_constraints(text):
    """Return (comparison, number, unit) triples; preserve the comparison."""
    rules = set()
    for match in NUMBER_RULE.finditer(text):
        operator, number, unit = match.groups()
        unit = (unit or '').lower()
        # These usually begin the next clause rather than describe a unit.
        if unit in {'and', 'or', 'of', 'for', 'in', 'to', 'with', 'without'}:
            unit = ''
        if len(unit) > 2 and unit.endswith('s'):
            unit = unit[:-1]
        rules.add((OPERATORS[operator.lower()], number.replace(',', ''), unit))
    return rules


def negative_constraint_text(text):
    # A user's difficulty ("I don't understand") is not a prohibition.
    return re.sub(r"\bI\s+(?:do not|don't|dont)\s+(?:get|understand|know)\b",
                  '', text, flags=re.I)


def has_negative_constraint(term, text, same_term):
    """Look for the term in a negative clause, not just anywhere in the output."""
    # Keep the previously supported, common recursion/iteration paraphrase.
    if term in {'recursion', 'recursive'} and re.search(r'\biterative\b', text, re.I):
        if not re.search(r'\b(?:recursion|recursive)\b', text, re.I):
            return True
    for clause in re.split(r'[,;.!?\n]|\b(?:but|however|instead|then|while)\b', text.lower()):
        negative = re.search(r"\b(?:without|avoid|never|not|don't|dont|no|other than|exclude|excluding)\b|\bnon-", clause)
        if negative:
            words = re.findall(r"[a-z][a-z0-9_'-]*", clause[negative.end():])[:10]
            if any(same_term(term, word) for word in words):
                return True
    return False


def check_explicit_constraints(original, optimized, prohibited_terms, same_term):
    warnings = []
    original_rules = numerical_constraints(original)
    optimized_rules = numerical_constraints(optimized)
    for rule in sorted(original_rules - optimized_rules):
        warnings.append({'type': 'unverified_numeric_constraint', 'severity': 'review',
                         'values': list(rule)})
    # The number may survive even if a unit changes. Keep explicit common
    # measurement units, even when no comparison word precedes the quantity.
    units = r'kg|mg|g|km|cm|mm|m|ml|l|ms|s|gb|mb|kb|bytes?|hours?|minutes?|seconds?|days?|weeks?|months?|years?|words?|percent|%'
    unit_pattern = r'(?<!\w)([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(' + units + r')(?!\w)'
    def quantities(text):
        return {(n.replace(',', ''), u.lower().rstrip('s') if len(u) > 2 else u.lower())
                for n, u in re.findall(unit_pattern, text, re.I)}
    for quantity in sorted(quantities(original) - quantities(optimized)):
        warnings.append({'type': 'unverified_quantity', 'severity': 'review', 'values': list(quantity)})
    for term in set(prohibited_terms(negative_constraint_text(original))):
        # A numeric comparison is checked above; not a prohibited subject.
        if term in {'less', 'more', 'fewer', 'longer', 'later'}:
            continue
        if not has_negative_constraint(term, optimized, same_term):
            warnings.append({'type': 'unverified_prohibition', 'severity': 'review', 'value': term})
    # Exclusive requirements are important even if the subject still appears.
    # This is deliberately conservative: unknown paraphrases cause review.
    for match in re.finditer(r'\bonly\s+([^,.;!?\n]+)', original, re.I):
        phrase = ' '.join(match.group(1).lower().split())
        normalized = ' '.join(optimized.lower().split())
        normalized = re.sub(r'\bnot only\b', '', normalized)
        before = r'\bonly ' + re.escape(phrase) + r'(?!\w)'
        after = r'(?<!\w)' + re.escape(phrase) + r' only\b'
        if not re.search(before, normalized) and not re.search(after, normalized):
            warnings.append({'type': 'unverified_exclusivity', 'severity': 'review', 'value': phrase})
    return warnings


def direct_content_words(prompt, meaningful_words):
    """For direct instructions, also check lowercase content (not just names)."""
    if not re.match(r'^\s*(?:please\s+)?(?:write|explain|describe|create|show|use|'
                    r'generate|implement|design|give|make|draw|plot|convert|calculate|'
                    r'compare|summarize|translate|list|solve|add|remove|provide)\b', prompt, re.I):
        return []
    # Generic instruction vocabulary can be rephrased; content is not a topic list.
    generic = {'script', 'program', 'briefly', 'simply', 'short', 'long', 'minimum',
               'maximum', 'least', 'most', 'fewer', 'less', 'over', 'under', 'than',
               'now', 'about', 'must', 'just', 'up', 'instead'}
    return sorted(set(meaningful_words(prompt)) - generic)
