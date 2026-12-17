"""Minimal starter module for onboarding PACT-Factory."""


def greet(name: str = "world") -> str:
    """Return a greeting for *name*."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be blank")
    return f"Hello, {cleaned}!"
