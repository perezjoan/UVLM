TASK_TYPES = {
    "numeric": "Reads the number the answer states (bare, the only number, or 'Answer: N'); otherwise NA",
    "category": "Returns the full text response stripped (for classifications)",
    "boolean": "Reads a stated yes/no/true/false and normalizes to 1/0; otherwise NA",
    "text": "Returns raw response as-is (for descriptions, free-form)",
}

ADVANCED_REASONING_FORMATS = {
    "numeric": (
        "First, describe what you observe and explain your reasoning step by step.\n"
        "Then, on the last line, write only: ANSWER: <integer>"
    ),
    "category": (
        "First, describe what you observe and explain your reasoning step by step.\n"
        "Then, on the last line, write only: ANSWER: <category number>"
    ),
    "boolean": (
        "First, describe what you observe and explain your reasoning step by step.\n"
        "Then, on the last line, write only: ANSWER: <yes or no>"
    ),
}

ADVANCED_REASONING_MAX_TOKENS = 1024


def with_reasoning_directive(prompt: str, task_type: str) -> str:
    """The prompt with the reasoning directive of this task type at its end, unless the prompt already asks for
    an ANSWER line (the repository notebooks pass the directive as FORMAT; it is not added twice)."""
    directive = ADVANCED_REASONING_FORMATS.get(task_type)
    if not directive or "answer:" in prompt.lower():
        return prompt
    return f"{prompt.rstrip()}\n\n{directive}"


def build_prompt(role: str, task: str, theory: str, format_spec: str) -> str:
    """Assemble a full prompt from the four UVLM prompt components."""
    return f"{role}\n\n{task}\n\n{theory}\n\n{format_spec}".strip()
