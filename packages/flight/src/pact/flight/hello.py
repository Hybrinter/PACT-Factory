"""Minimal starter module for the pact.flight package."""


def greet(name: str = "world") -> str:
    """Return a greeting for *name*."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be blank")
    return f"Hello, {cleaned}!"
