"""Answer parsers (UVLM 4.3.0).

Rule: a value is parsed only where the answer states it, plainly; anything else is "NA". A wrong value is worse
than "NA": nothing is guessed from what a sentence describes. Bare answers ("yes", "no", "3") are parsed exactly
as in 4.2.0.

What 4.2.0 did and 4.3.0 no longer does: parse_boolean looked for letters anywhere in the answer, negatives first,
and its list held the single letter "n", so "Yes, a van is being unloaded" was returned as 0; parse_numeric
returned the last digits of the answer and read a hyphen as a minus, so "2-3" gave -3, "2 out of 4" gave 4 and the
last bullet of a numbered list passed for the answer; in reasoning mode, a trace with no ANSWER line was parsed as
a whole.

The public names (parse_numeric, parse_boolean, parse_category, parse_text, parse_response,
parse_advanced_reasoning_response) and their return values are unchanged.
"""

import bisect
import re

SHORT = 300             # characters: a longer answer is read only through a final statement
WINDOW = 2000           # characters: of a very long text, only the start and the end are looked at


def _text(raw):
    """The answer as plain text: quotes of other alphabets, markdown stars and the unicode minus are normalised."""
    text = "" if raw is None else str(raw)
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("−", "-"),
                 ("–", "-"), ("—", "-"), ("*", ""), ("`", "")):
        text = text.replace(a, b)
    return text.strip()


def _flat(text):
    """One line, single spaces, lower case: what the patterns below are written for."""
    return re.sub(r"\s+", " ", text).lower()


_NEGATION = re.compile(r"\b(?:not|never|no|none|cannot|without|neither|nor|hardly|nothing|nobody)\b|n't\b")


# ---------------------------------------------------------------------------------------------------------
# yes / no
# ---------------------------------------------------------------------------------------------------------
# what may follow a yes or a no that is an answer: punctuation, a dash (not the hyphen of "No-parking"), a quote
# that closes (not the one that opens: No "loading zone" sign), an opening bracket, the end
_AFTER = r"(?= ?(?:[.,;:!?…)\]}]|-(?![a-z])|[\"'](?![a-z])|\(|$))"
_OPENS = re.compile(r"^\W{0,8}(yes|no)\b" + _AFTER)
_STATED = re.compile(r"\b(?:answer|response)\b[\"']? ?(?:(?:is|would be) ?[:=]?|[:=]) ?[\"']?(yes|no|true|false)\b"
                     r"(?:" + _AFTER + r"|(?= (?:because|since|as)\b))")  # "the answer is yes because a van is unloading"
_SO = re.compile(r"\b(?:so|therefore|thus|hence),? (?:the answer is )?(yes|no)\W{0,6}$")
# a yes or a no standing on its own anywhere in the answer: before punctuation, a slash or the end
_ALONE = re.compile(r"(?<![a-z'-])(yes|no)(?![a-z'-])(?= ?(?:[.,;:!?/)\]}\"]|$))")
# the model declines to answer: neither yes nor no
_DECLINED = re.compile(
    r"\b(?:cannot|can't|can not|could not|couldn't|unable to|not able to|impossible to|hard to|difficult to|"
    r"not possible to|no way to) (?:[a-z]+ly )?(?:be )?(?:[a-z]+ly )?"
    r"(?:determined?|tell|told|say|said|assess(?:ed)?|judged?|know|known|answer(?:ed)?|confirm(?:ed)?|conclude|"
    r"decide|verify|verified|view|identify|give)\b"
    r"|\b(?:not sure|unsure|not clear|isn't clear|unclear|uncertain|not certain|unknown|undetermined|inconclusive|"
    r"not applicable|don't know|do not know|no idea|does not allow|doesn't allow|could be either|"
    r"cannot see the image|can't see the image|no image)\b|\bn/a\b")


def _denied(flat, at):
    """True when a negation stands before position `at` in its own clause ("I do not think the answer is yes")."""
    start = max(flat.rfind(c, 0, at) for c in ".;!?,")
    return bool(_NEGATION.search(flat[start + 1:at]))


def read_boolean(raw):
    """'1' for yes, '0' for no, 'NA' for anything that does not state one of them.

    Read: a bare yes, no, true, false, y, n, 1 or 0; an answer that opens with yes or no followed by punctuation
    ("Yes, a van is being unloaded", "No."); "the answer is yes" (also as JSON, {"answer": "no"}); a close such
    as ", so yes." Not read: a sentence that opens with the word "No" as in "No vehicle is loading", "No idea"
    or "No-parking zone" (what follows decides, and that is not read); a description ("A van is visible",
    "Nothing is being loaded"); an answer in which the other word also stands on its own ("yes or no", "No,
    wait, yes."), or that declines ("I am not sure", "it cannot be determined"); a negated statement ("I do not
    think the answer is yes"); "the answer is no longer clear" (the word must be followed by punctuation)."""
    text = _text(raw)
    bare = text.lower().strip(" .!,:;\"'()[]<>")
    if bare in ("yes", "y", "true", "1"):
        return "1"
    if bare in ("no", "n", "false", "0"):
        return "0"
    head, line_break, rest = text.partition("\n")
    if line_break and head.strip().lower().strip(" .!,:;\"'()[]<>") in ("yes", "no"):
        text = head.strip() + ". " + rest  # the word alone on the first line opens the answer
    flat = _flat(text)
    if len(flat) > 2 * WINDOW:
        flat = flat[:WINDOW] + " ... " + flat[-WINDOW:]
    if _DECLINED.search(flat):
        return "NA"
    said = set()
    m = _OPENS.match(flat)
    if m:
        said.add(m.group(1))
    for m in list(_STATED.finditer(flat)) + list(_SO.finditer(flat)):
        if _denied(flat, m.start()):
            return "NA"
        said.add(m.group(1))
    values = {"1" if word in ("yes", "true") else "0" for word in said}
    if len(values) != 1:
        return "NA"
    value = values.pop()
    other = "no" if value == "1" else "yes"  # the answer also says the opposite, standing on its own: neither
    return "NA" if any(m.group(1) == other for m in _ALONE.finditer(flat)) else value


# ---------------------------------------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------------------------------------
_DIGITS = re.compile(r"(?<![A-Za-z_\d])(?<!\d\.)\d+(?:,\d+)*(?:\.\d+)?(?!\d)(?![A-Za-z]+\d)")  # not 0x10, 1e9, 4x4
_LIST_ITEM = re.compile(r"(?m)^[ \t]*(?:\((\d{1,6})\)[ \t]*|(\d{1,6})[.)][ \t]+)(?=\S)")  # "1. text", "2) text", "(3) text"
_LABEL = re.compile(r"(?mi)^[ \t]*(?:step|item|point|option|part|stage)[ \t]+(\d{1,6})\b")
_ASIDE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_SCALE = re.compile(r" ?(?:/ ?\d+(?:\.\d+)?|out of \d+(?:\.\d+)?|of \d+(?:\.\d+)?(?! ?[A-Za-z])|"
                    r"on (?:a|the) (?:scale|\d)[^.;!?\n]*)", re.I)
_HEDGE = re.compile(r"(?:\b(?:about|approximately|around|roughly|exactly|only|just) )?-?$")
# a final statement: the words that stand just before the number
_FINAL = re.compile(
    r"(?:\b(answer|total|count|score|level|rating|result|number)\b[\"']?(?: [^.;!?\d]{0,60}?)? ?(?:\bis\b|\bare\b|\bwas\b|=|:) ?[\"']?$"
    r"|= ?$"
    r"|\b(?:so|therefore|thus|hence|consequently|which makes|that makes|making|gives|giving|equals),? "
    r"?(?:there (?:is|are|was|were) )?(?:a total of )?$)")
_LABELLED = re.compile(r"\b(?:level|score|rating|answer|total|count) ?$")  # "Level 2": only when nothing follows
_SCALE_LABEL = re.compile(r"\b(?:level|score|rating|band|class|grade|category) ?$")  # "level 1 or level 2": two values
# the one number of a short answer may follow one of these
_LEAD = re.compile(r"(?:\bthere (?:is|are)|\bthere's|\bi (?:can )?(?:see|count)|\bi (?:would |'d )?(?:rate|give|score) (?:it|this)"
                   r"(?: a| an| as)?|\bi (?:would |'d )?say|\bit is|\bit's|\bthis is(?: a| an)?|\bthat is(?: a| an)?|"
                   r"\bthat's(?: a| an)?) ?$")
# a bound is not a value: "more than 5", "at least 3", "up to 4", "3 or more", "3+"
_BOUND_BEFORE = re.compile(r"(?:\b(?:more than|less than|fewer than|greater than|over|above|under|below|at least|at most|"
                           r"up to|no more than|no fewer than|no less than|not more than|exceeds?|exceeding|minimum of|"
                           r"maximum of)|[<>≥≤]) ?-?$")
_BOUND_AFTER = re.compile(r" ?(?:\+|or more\b|or fewer\b|or less\b|and more\b|and above\b|plus\b|at least\b|at most\b|"
                          r"minimum\b|maximum\b|max\b|or so\b)", re.I)
# brackets that take the number back or bound it: "3 (or more)", "3 (maybe 4)"
_ASIDE_CHOICE = re.compile(r" ?[(\[] ?(?:or|maybe|perhaps|possibly|probably|at least|at most|up to|if)\b", re.I)
# after the number, these words mean that the answer goes on to say something else
_GOES_ON = {"would", "could", "should", "might", "may", "means", "mean", "meaning", "if", "but", "not", "or", "and",
            "plus", "than", "while", "whereas", "although", "though", "except", "however", "which", "too", "either",
            "neither", "no", "none", "nor", "without", "unless", "because", "least", "most", "minimum", "maximum"}
_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_QUANTITY = re.compile(r"\b(?:" + "|".join(_NUMBER_WORDS) + r"|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
                       r"thousand|dozen|couple|half|thirds?|quarters?|several|many|few)\b", re.I)
_WORD_ONLY = re.compile(r"\W*(" + "|".join(_NUMBER_WORDS) + r")\W*", re.I)
_COUNT_WORDS = re.compile(r"\b(?:both|a pair|a single|a couple)\b")
# what may stand before "there are", "I count": nothing, or a short opening such as "In the image,"
_INTRO = re.compile(r"\W*(?:(?:the )?(?:final )?answer(?: is)? ?:? ?)?"
                    r"(?:(?:yes|well|ok|okay|sure|certainly|overall|here|currently),? ?"
                    r"|(?:in|on|from|at|based on|looking at|according to)\b[^,.;!?]{0,40}, ?"
                    r"|(?:in|on|at) (?:[a-z']+ ){1,4})?")


def _in_words(flat):
    """True when a text gives a quantity in words ("two trucks", "both", "several")."""
    return bool(_QUANTITY.search(flat) or _COUNT_WORDS.search(flat))


def _numbers(text):
    """(numbers, listed): every number of a text as a dict (value as text, or None when it has more than 15
    digits; at, end; aside = inside brackets), and whether the text holds a numbered list. Left out: the numbers
    that open a list item ("1. A car", "(2) A van", and a lone number that continues such a list), labels at the
    start of a line ("Step 2"), digits glued to a name (F1, point_12), ordinals (2nd), names written with a digit
    and a hyphen (3-wheeler, 2-lane). A hyphen is a minus sign only where it opens a number: "2-3" holds 2 and 3.
    "1,000" is one number; "1,2" is two."""
    skip, items = set(), []
    for m in _LIST_ITEM.finditer(text):
        g = 1 if m.group(1) else 2
        skip.add(m.start(g))
        items.append(int(m.group(g)))
    listed = bool(items)
    for m in _LABEL.finditer(text):
        skip.add(m.start(1))
        listed = True
    if items:  # "1. A car / 2": a last line holding only the next number continues the list
        last = text.split("\n")[-1]
        m = re.fullmatch(r"\W*(\d{1,6})[.)]?\W*", last)
        if m and int(m.group(1)) == items[-1] + 1:
            skip.add(len(text) - len(last) + m.start(1))
    asides = [m.span() for m in _ASIDE.finditer(text)]
    opens = [a for a, _ in asides]
    found = []
    for m in _DIGITS.finditer(text):
        if m.start() in skip or re.match(r"(?:st|nd|rd|th)\b|-[A-Za-z]", text[m.end():m.end() + 3], re.I):
            continue  # an ordinal (2nd), a name written with a digit (3-wheeler, 2-lane)
        whole, _, decimals = m.group(0).partition(".")
        parts = whole.split(",")
        grouped = len(parts) > 1 and len(parts[0]) <= 3 and all(len(x) == 3 for x in parts[1:])
        pieces = [("".join(parts), m.start(), m.end())] if grouped or len(parts) == 1 else []
        if not pieces:  # "1,2,3": a list written without spaces
            at = m.start()
            for k, part in enumerate(parts):
                pieces.append((part, at, at + len(part) + (len(decimals) + 1 if decimals and k == len(parts) - 1 else 0)))
                at += len(part) + 1
        for k, (digits, at, end) in enumerate(pieces):
            value = None
            if len(digits) <= 15:
                x = float(digits + ("." + decimals if decimals and k == len(pieces) - 1 else ""))
                if at > 0 and text[at - 1] == "-" and (at == 1 or text[at - 2] in " \t\n(:=["):
                    x = -x
                value = str(int(x)) if x.is_integer() else repr(round(x, 6))
            i = bisect.bisect_right(opens, at) - 1
            found.append({"value": value, "at": at, "end": end, "aside": i >= 0 and at < asides[i][1]})
    return found, listed


def _goes_on(text, number, value):
    """True when what follows a number says something else than its unit: another quantity in words, or a word
    such as "and", "or", "but", "would". The scale of the number and asides in brackets are passed over."""
    scale = _SCALE.match(text, number["end"])
    tail = _ASIDE.sub(" ", text[scale.end() if scale else number["end"]:])
    words = re.findall(r"[a-z']+", tail.lower())
    if len(words) > 12 or any(w in _GOES_ON or w.endswith("n't") for w in words):
        return True
    if sum(1 for ch in tail if ord(ch) > 0x24F and ch.isalpha()) > 3:  # a sentence in another script: not read
        return True
    return any(str(_NUMBER_WORDS.get(w.lower(), w)) != value for w in _QUANTITY.findall(tail))


def read_numeric(raw, concluded=False, answered=False):
    """The number an answer states, as text, or 'NA'.

    Read: a bare number ("3", "3 vehicles", "about 3"); the only number of a short answer when it opens the
    answer or follows "there are", "I count", "I see", "it is", "this is a" ("There are 3 vehicles."); a final
    statement, whatever came before it ("2 cars and 1 truck, so 3", "Answer: 3", "Total: 3", "the count of
    people is 3", "2 + 1 = 3"); "Level 2" alone. The number may carry its scale ("2 out of 4", "3/4") and
    asides in brackets ("3 (2 cars and 1 truck)"). A number written as a word is read when it is the whole
    answer ("Two"). "Answer: 3" stands above other labelled values ("Confidence score: 0.9", "Total: 5").
    Not read (NA): several numbers with no final statement ("3 cars, 2 vans and 1 truck", "I count 4 vehicles.
    1 is stopped."), two final statements that differ ("The score is 2. The total is 3."), ranges and choices
    ("2-3", "1 or 2", "level 1 or level 2"), bounds ("more than 5", "3+", "3 at least", "below level 2"), an
    answer that goes on after the number with "and", "or", "but", "would" or another quantity ("3 cars and a
    truck"), a number that follows a count given in words ("One truck is stopped. There are 2 lanes.", "Two
    trucks are parked, so 1 lane is left."), a share ("1/3 of the road"), a name ("3-wheeler", "2-lane road"),
    a sentence in another alphabet, a numbered list, a number of more than 15 digits, anything without a number.
    With concluded=True (the last line of a reasoning trace) only a bare number or a final statement is read.
    With answered=True (the text follows an "ANSWER:" marker) the number that opens the text is that answer."""
    text = _text(raw)
    m = re.fullmatch(r"\W*<\s*(-?\d[\d.,]*)\s*>\W*", text)
    if m:  # "<3>": the brackets of the directive's own template (ANSWER: <integer>) kept around the value
        text = m.group(1)
    long = len(text) > SHORT
    if len(text) > WINDOW:
        text = text[-WINDOW:]  # only the end can hold a final statement
    numbers, listed = _numbers(text)
    if not numbers:
        m = _WORD_ONLY.fullmatch(text)
        return str(_NUMBER_WORDS[m.group(1).lower()]) if m else "NA"
    stated = [n for n in numbers if not n["aside"]]
    if not stated:  # a number in brackets is an aside, unless the brackets are the whole answer: "(3)"
        alone = len(numbers) == 1 and re.fullmatch(r"\W*[(\[]\W*-?[\d.,]+\W*[)\]]\W*", text)
        return (numbers[0]["value"] or "NA") if alone else "NA"
    core = []  # without the numbers of a scale: in "2 out of 4" the 4 is not an answer
    for n in stated:
        scale = _SCALE.match(text, core[-1]["end"]) if core else None
        if not (scale and n["at"] < scale.end()):
            core.append(n)

    def reads(n, before):
        if n["value"] is None or _BOUND_BEFORE.search(before):
            return False
        if _BOUND_AFTER.match(text, n["end"]) or _ASIDE_CHOICE.match(text, n["end"]):
            return False
        scale = _SCALE.match(text, n["end"])
        if scale and "/" in scale.group(0) and re.match(r" ?of\b", text[scale.end():scale.end() + 4], re.I):
            return False  # "1/3 of the road": a share, not a score on a scale
        return not _goes_on(text, n, n["value"])

    def before_of(n):
        return _HEDGE.sub("", _flat(text[max(0, n["at"] - 140):n["at"]]))

    # final statements: every number announced as the answer ("Answer: 3", "Total: 3", "so 3"), and the numbers
    # that carry the label of a scale ("level 1 or level 2")
    finals, labelled = [], []
    for k, n in enumerate(core):
        before = before_of(n)
        final = _FINAL.search(before)
        if final and not _denied(before, final.start()):
            finals.append((n, before, "answer" if final.group(1) == "answer" else "word" if final.group(1) else "so"))
        elif answered and k == 0 and not any(ch.isalpha() for ch in before):
            finals.append((n, before, "answer"))  # the number that opens what follows "ANSWER:"
        elif _SCALE_LABEL.search(before):
            labelled.append(n)
    if finals:
        # "Answer: 3" stands above "Confidence score: 0.9" or "Total: 5"; otherwise every statement counts, and
        # two statements that give different values are no answer
        answers = [f for f in finals if f[2] == "answer"]
        pool = [f for f in finals if f[2] != "word"] if answers else finals
        values = {f[0]["value"] for f in pool} | (set() if answers else {x["value"] for x in labelled})
        n, before, _ = pool[-1]
        known = {id(f[0]) for f in finals} | {id(x) for x in labelled}
        if len(values) != 1 or any(id(x) not in known for x in core if x["at"] > n["at"]):
            return "NA"
        if all(f[2] == "so" for f in pool) and _in_words(_flat(text[:n["at"]])):
            return "NA"  # "Two trucks are parked, so 1 lane is left": the count was given in words
        return n["value"] if reads(n, before) else "NA"
    last = core[-1]
    before = before_of(last)
    scale = _SCALE.match(text, last["end"])
    nothing_after = not _ASIDE.sub("", text[scale.end() if scale else last["end"]:]).strip(" .!\"')]")
    label = _LABELLED.search(before)
    if label and len(core) == 1 and nothing_after and not _NEGATION.search(before):
        bound = _BOUND_BEFORE.search(before[:label.start()])  # "below level 2", "at least level 2"
        return last["value"] if reads(last, before) and not bound else "NA"
    whole = len(numbers) == 1 and re.fullmatch(r"\W*-?[\d.,]+\W*", text)
    if concluded or long or listed:
        return last["value"] if whole and not listed and reads(last, _flat(text[:last["at"]])) else "NA"
    # the only number of a short answer: it opens the answer, or follows "there are", "I count", "it is"
    if len(core) != 1:
        return "NA"
    before_raw = _flat(text[:last["at"]])
    before = _HEDGE.sub("", before_raw)
    if any(ch.isalpha() for ch in before):  # letters of any alphabet
        lead = _LEAD.search(before)
        if not lead or _NEGATION.search(before) or _in_words(before) or not _INTRO.fullmatch(before[:lead.start()]):
            return "NA"
    return last["value"] if reads(last, before_raw) else "NA"


# ---------------------------------------------------------------------------------------------------------
# categories and free text: as UVLM reads them (nothing to repair there)
# ---------------------------------------------------------------------------------------------------------
_PREFIXES = ("The answer is:", "Answer:", "Category:", "Classification:", "This is a", "This is an",
             "This appears to be a", "This appears to be an", "I would classify this as",
             "This can be classified as", "Based on the image,", "Looking at the image,")


def read_category(raw):
    text = str(raw).strip()
    for prefix in _PREFIXES:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    text = text.rstrip(".")
    if "\n" in text:
        first = text.split("\n")[0].strip()
        if first and len(first) < 100:
            text = first
    return text if text else "NA"


def read_text(raw):
    text = " ".join(str(raw).strip().split())
    return text if text else "NA"


def read_answer(raw, task_type):
    """The value kept for an answer of this type."""
    if task_type == "numeric":
        return read_numeric(raw)
    if task_type == "boolean":
        return read_boolean(raw)
    if task_type == "category":
        return read_category(raw)
    return read_text(raw)


_ANSWER_LINE = re.compile(r"^\W*(?:the\s+)?(?:final\s+)?answer\s*:\s*(.*)$", re.I)
# a line that announces the value on the next one: "So, the count of people is:", "Total:"
_ANNOUNCES = re.compile(r"\b(?:total|count|number|answer|result|score|level)\b[^:\n]{0,80}\b(?:is|are) ?:$"
                        r"|^\W*(?:the )?(?:final )?(?:total|answer|result|count|score) ?:$", re.I)


def read_reasoning(raw, task_type):
    """A reasoning trace (S3). The value is on the line that starts with ANSWER:, wherever that line is (a recap
    written after it does not hide it); two such lines that state different values give NA. Failing that, an
    "ANSWER:" written inside one of the last five lines, as UVLM looks for it. A trace with neither did not
    conclude as asked: one short line is read as a plain answer; otherwise, for a number or a yes/no, the last
    line is read only if it is a bare value or a final statement ("Therefore, there are 4 stopped vehicles",
    "..., so yes"), or the value announced by the line before ("The count is:" / "3"); never the whole trace,
    where the last number of a list used to pass for the answer. A category trace with no ANSWER is NA."""
    text = str(raw).strip()
    lines = text.split("\n")

    def told(said):  # what follows an ANSWER: marker
        return read_numeric(said, answered=True) if task_type == "numeric" else read_answer(said, task_type)

    marked = []
    for i, line in enumerate(lines):
        m = _ANSWER_LINE.match(_text(line))
        if m:
            marked.append((i, m.group(1).strip() or next((x.strip() for x in lines[i + 1:] if x.strip()), "")))
    if marked:
        # the last ANSWER line must give a value; an earlier one without a value (the directive repeated,
        # "Answer: let me count") is not a second answer
        read = [told(said) for _, said in marked]
        values = {v for v in read if v != "NA"}
        return {"answer": values.pop() if len(values) == 1 and read[-1] != "NA" else "NA",
                "reasoning": "\n".join(lines[:marked[-1][0]]).strip(), "raw": text}
    body = [i for i, line in enumerate(lines) if line.strip()]
    for i in reversed(body[-5:]):
        m = re.search(r"answer\s*:\s*(.+)", _text(lines[i]), re.I)
        if m:
            return {"answer": told(m.group(1).strip()), "reasoning": "\n".join(lines[:i]).strip(),
                    "raw": text}
    if task_type not in ("numeric", "boolean"):
        return {"answer": "NA" if task_type == "category" else read_answer(text, task_type), "reasoning": text, "raw": text}
    full = _text(text)
    if "\n" not in full and len(full) <= SHORT:  # one short line, no reasoning written: a plain answer
        return {"answer": read_answer(full, task_type), "reasoning": text, "raw": text}
    rows = [x.strip() for x in full.split("\n") if x.strip()]
    last = rows[-1] if rows else ""
    if task_type == "boolean":
        return {"answer": read_boolean(last), "reasoning": text, "raw": text}
    if re.match(r"[-•·>+] ", last):  # "- 3": an item of a list, not a conclusion
        return {"answer": "NA", "reasoning": text, "raw": text}
    if len(rows) >= 2 and len(last) <= 40 and _ANNOUNCES.search(rows[-2]):  # the value announced by the line before
        short = len(re.findall(r"[A-Za-z']+", last)) <= 3
        return {"answer": read_numeric(last) if short else "NA", "reasoning": text, "raw": text}
    # a lone number that continues a numbered list ("1. A truck / 2") is the list going on, not a conclusion
    tail = full[-WINDOW:]
    here = [n for n in _numbers(tail)[0] if n["at"] >= len(tail) - len(tail.split("\n")[-1])]
    in_list = re.fullmatch(r"\W*\d+[.)]?\W*", last) and not here
    return {"answer": "NA" if in_list else read_numeric(last, concluded=True), "reasoning": text, "raw": text}


# ---------------------------------------------------------------------------------------------------------
# UVLM's names
# ---------------------------------------------------------------------------------------------------------
parse_numeric = read_numeric
parse_boolean = read_boolean
parse_category = read_category
parse_text = read_text
parse_response = read_answer
parse_advanced_reasoning_response = read_reasoning
