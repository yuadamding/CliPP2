"""Tumor data, canonical TSV and regional-directory input/output."""
from math import isfinite


class TumorTxtError(ValueError):
    """A tumor input violates the documented format."""


def _identifier(value: object, *, name: str) -> str:
    text = str(value)
    if (not text or text == "." or text.startswith("#") or text != text.strip()
            or any(character in text for character in "\0\t\r\n")):
        raise TumorTxtError(
            f"{name} must be a nonempty string without surrounding whitespace, "
            "NULs, tabs, or newlines."
        )
    return text


def _safe_tumor_id(value: object) -> str:
    tumor_id = _identifier(value, name="tumor_id")
    if tumor_id in {".", ".."} or "/" in tumor_id or "\\" in tumor_id:
        raise TumorTxtError("tumor_id must be a safe single path component without separators.")
    return tumor_id


def _finite_float(value: object, *, name: str) -> float:
    if str(value) == ".":
        raise TumorTxtError(f"{name} may not be missing.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise TumorTxtError(f"{name} must be numeric.") from exc
    if not isfinite(numeric):
        raise TumorTxtError(f"{name} must be finite.")
    return numeric
