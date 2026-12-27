"""ISO 10303-21 ("Part 21") clear-text encoding.

Knows the file syntax only: entity instances, references and values. What the
entities mean is up to the callers.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from typing import NamedTuple


class Ref(NamedTuple):
    """Reference to an entity instance, written ``#id``."""

    id: int


class Enum(NamedTuple):
    """Enumeration or logical value, written ``.NAME.``."""

    name: str


class Raw(NamedTuple):
    """Text that is written as it is, such as ``$``, ``*`` or a typed value."""

    text: str


TRUE = Enum("T")
FALSE = Enum("F")
OMITTED = Raw("$")
DERIVED = Raw("*")


def encode_string(text: str) -> str:
    """Quote *text*, escaping what the Part 21 basic alphabet cannot hold."""
    out = []
    for char in text:
        if char in "'\\":
            out.append(char * 2)
        elif " " <= char <= "~":
            out.append(char)
        elif ord(char) <= 0xFFFF:
            out.append(f"\\X2\\{ord(char):04X}\\X0\\")
        else:
            out.append(f"\\X4\\{ord(char):08X}\\X0\\")
    return "'" + "".join(out) + "'"


def encode_real(value: float) -> str:
    """Write a real number, which needs a decimal point even with an exponent."""
    mantissa, _, exponent = repr(float(value) + 0.0).partition("e")
    if "." not in mantissa:
        mantissa += "."
    return f"{mantissa}E{exponent}" if exponent else mantissa


def encode(value: object) -> str:
    """Encode one parameter of an entity instance."""
    if isinstance(value, Ref):
        return f"#{value.id}"
    if isinstance(value, Enum):
        return f".{value.name}."
    if isinstance(value, Raw):
        return value.text
    if isinstance(value, str):
        return encode_string(value)
    if isinstance(value, bool):
        return encode(TRUE if value else FALSE)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return encode_real(value)
    if isinstance(value, Sequence):
        return "(" + ",".join(encode(item) for item in value) + ")"
    raise TypeError(f"Cannot encode {type(value).__name__} in a STEP file.")


def _record(name: str, params: Sequence[object]) -> str:
    return f"{name}({','.join(encode(p) for p in params)})"


def _version() -> str:
    """Return the name and version of the program, for the file header."""
    try:
        return f"Optiland {metadata.version('optiland')}"
    except metadata.PackageNotFoundError:
        return "Optiland"


class Part21File:
    """Entity instances of one STEP file, numbered in the order they are added."""

    def __init__(self) -> None:
        self._lines: list[str] = []

    def _append(self, body: str) -> Ref:
        ref = Ref(len(self._lines) + 1)
        self._lines.append(f"#{ref.id}={body};")
        return ref

    def add(self, name: str, *params: object) -> Ref:
        """Add a simple entity instance and return a reference to it."""
        return self._append(_record(name, params))

    def add_complex(self, *parts: tuple[object, ...]) -> Ref:
        """Add a complex instance from ``(name, *params)`` partial entities.

        Args:
            *parts: The partial entities, in alphabetical order as Part 21
                requires.
        """
        return self._append(
            "(" + "".join(_record(str(name), params) for name, *params in parts) + ")"
        )

    def text(self, name: str, schema: str) -> str:
        """Return the complete file.

        Args:
            name: Name recorded in the file header.
            schema: Schema identifier of the entities.
        """
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")
        blank = [""]
        header = [
            _record("FILE_DESCRIPTION", [["Optiland lens model"], "2;1"]),
            _record("FILE_NAME", [name, now, blank, blank, _version(), "Optiland", ""]),
            _record("FILE_SCHEMA", [[schema]]),
        ]
        return "\n".join(
            [
                "ISO-10303-21;",
                "HEADER;",
                *(f"{line};" for line in header),
                "ENDSEC;",
                "DATA;",
                *self._lines,
                "ENDSEC;",
                "END-ISO-10303-21;",
                "",
            ]
        )
