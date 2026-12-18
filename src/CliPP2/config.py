"""Settings for fixed-multiplicity clustering."""

from dataclasses import dataclass
from typing import Final

DEVICES: Final = ("cpu", "cuda")
SMF_MODES: Final = ("off", "high", "all")
CLONALITY_MODES: Final = ("legacy", "raw-diploid", "raw-joint-diploid")
DEFAULT_DEVICE: Final = "cpu"
DEFAULT_MAX_CLUSTERS: Final = 20
DEFAULT_MISSING_COUNTS: Final = "zero_alt"


def validate_missing_counts(value):
    if not isinstance(value, str) or value != DEFAULT_MISSING_COUNTS:
        raise ValueError("missing_counts must be 'zero_alt'.")


def _integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def validate_device(value):
    if value not in DEVICES:
        raise ValueError("device must be cpu or cuda.")


@dataclass(frozen=True, slots=True)
class FitConfig:
    """Order search and input settings for one fit."""

    max_clusters: int = DEFAULT_MAX_CLUSTERS
    cpu_threads: int | None = None
    missing_counts: str = DEFAULT_MISSING_COUNTS
    device: str = DEFAULT_DEVICE
    smf_profile: str = "high"
    clonality: str = "legacy"

    def __post_init__(self):
        _integer(self.max_clusters, "max_clusters")
        if self.cpu_threads is not None:
            _integer(self.cpu_threads, "cpu_threads")
            if self.cpu_threads > 2**31 - 1:
                raise ValueError("cpu_threads must fit a positive int32.")
        validate_missing_counts(self.missing_counts)
        validate_device(self.device)
        if not isinstance(self.smf_profile, str) or self.smf_profile not in SMF_MODES:
            raise ValueError("smf_profile must be off, high or all.")
        if not isinstance(self.clonality, str) or self.clonality not in CLONALITY_MODES:
            raise ValueError(f"clonality must be one of {CLONALITY_MODES}.")

__all__ = ["FitConfig"]
