"""CliPP2: joint regional CCF clustering at fixed preprocessing multiplicity."""

from importlib import import_module

__version__ = "1.1.0"

_EXPORTS = {
    "FitConfig": ".config",
    "ProjectionError": ".kernel.distance_set",
    "FitResult": ".workflow",
    "SelectionUnresolved": ".kernel.clonal_search",
    "TumorData": ".io.data",
    "load_tumor_txt": ".io.tumor_txt",
    "run_workflow": ".workflow",
}

__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name: str):
    """Load fitting dependencies only when their public operation is used."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
