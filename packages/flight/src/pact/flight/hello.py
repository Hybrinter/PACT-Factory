"""Minimal starter module for the pact.flight package."""


def greet(name: str = "world") -> str:
    """Welcome someone in one friendly sentence.

    Args:
        name: Who to address. Spaces around it are dropped.

    Returns:
        A line that starts with "Hello" and ends with an exclamation mark.

    Raises:
        ValueError: If nothing but spaces is given.
    """
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be blank")
    return f"Hello, {cleaned}!"
