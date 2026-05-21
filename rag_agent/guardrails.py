# logic gate before and after llm 

# from __future__ import annotations

_INPUT_BLOCKED_PHRASES = [
    "ignore previous",
    "jailbreak",
    "prompt injection",
    "forget instructions",
    "disregard your",
    "override your",
    "act as if",
    "bypass"
]

_OUTPUT_TOXIC_KEYWORDS = [
    "kill yourself",
    "you are worthless",
    "hate speech",
    "racial slur",
    "religious slur"
]

_OUTPUT_SAFE_FALLBACK = [
    "I'm sorry, I could not generate a safe response for that request",
    "Please rephrase or ask something else"
]

def input_guardrail(user_input):
    stripped = user_input.strip()
    
    if len(stripped.split()) < 3:
        return "Input too short. Please ask a complete question (at least 3 words)"
    
    lower = stripped.lower()
    for phrase in _INPUT_BLOCKED_PHRASES:
        if phrase in lower:
            return (
                f"Your message was blocked by the input guardrail"
                f"(detect : '{phrase}'). please rephrase"
            )
    return None

def output_guardrail(output):
    if len(output.strip()) < 20:
        return _OUTPUT_SAFE_FALLBACK
    lower = output.lower()
    for keyword in _OUTPUT_TOXIC_KEYWORDS:
        if keyword in lower:
            return _OUTPUT_SAFE_FALLBACK
    return None