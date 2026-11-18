"""Consensus of several runs (UVLM 4.3.0).

Same signature and same reply as before (final_value, consensus_reached, agreement_ratio, all_values).

What changed from 4.2.0: with a numeric tolerance the groups were built around the first value met, so the
result depended on the order of the runs, and the value returned was the mean of the group, which no run gave
and which may not be on the scale (2, 3, 3 gave 2.67); a tie went to the first run; "NONE" and "N/A" counted as
missing, although they are real answers of a category.

Now: the result does not depend on the order of the runs; the value returned is one a run gave; a tie goes to
the smaller number (or the first word in alphabetical order) and is reported as no consensus. As before, NA
never wins while a run gave a value, and the agreement is counted over all runs. rests_on_cut() tells whether
the value kept needs a run that was cut at the token limit.
"""
import math
import statistics
from collections import Counter


def is_na(value):
    return value is None or str(value).strip() in ("", "NA")


def consensus(parsed_values, task_type, numeric_tolerance=0.0):
    """The value several runs agree on. Same reply as uvlm.consensus.compute_consensus, with three differences:
    the result does not depend on the order of the runs; with a tolerance, the value kept is one a run really
    gave (2, 3, 3 gives 3, not 2.67); a tie goes to the smaller number, or to the first word in alphabetical
    order, and is reported as no consensus. NA answers do not vote; the agreement is counted over all runs."""
    values = list(parsed_values)
    valid = [v for v in values if not is_na(v)]
    if not valid:
        return {"final_value": "NA", "consensus_reached": False, "agreement_ratio": 0.0, "all_values": values}
    numbers = None
    if task_type == "numeric":
        try:
            numbers = [float(v) for v in valid]
            if not all(math.isfinite(x) for x in numbers):
                numbers = None
        except (TypeError, ValueError, OverflowError):
            numbers = None
    if numbers is not None:
        tolerance = max(float(numeric_tolerance or 0.0), 0.0)
        middle = statistics.median(numbers)

        def group(c):
            return [v for v in numbers if v == c or abs(v - c) <= tolerance * max(abs(v), abs(c))]

        best = max(sorted(set(numbers)), key=lambda c: (len(group(c)), numbers.count(c), -abs(c - middle), -c))
        final = next(str(v).strip() for v, x in zip(valid, numbers) if x == best)
        agree = len(group(best))
    else:
        counts = Counter(str(v).strip() for v in valid)
        top = max(counts.values())
        final = sorted(k for k, n in counts.items() if n == top)[0]
        agree = top
    ratio = agree / len(values)
    return {"final_value": final, "consensus_reached": ratio > 0.5, "agreement_ratio": round(ratio, 2),
            "all_values": values}


def rests_on_cut(parsed_values, cut_flags, task_type, numeric_tolerance=0.0):
    """True when the value kept for several runs needs an answer that was cut at the token limit: the complete
    answers alone would give another value, or would not reach the majority that the whole set reaches. With one
    run, that is simply: the answer was cut."""
    values, flags = list(parsed_values), list(cut_flags)
    if len(values) != len(flags):
        return any(flags)
    if not any(flags):
        return False
    whole = consensus(values, task_type, numeric_tolerance)
    complete = [v for v, cut in zip(values, flags) if not cut]
    if not complete:
        return True
    alone = consensus(complete, task_type, numeric_tolerance)
    return alone["final_value"] != whole["final_value"] or (whole["consensus_reached"] and not alone["consensus_reached"])


compute_consensus = consensus
