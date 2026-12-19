"""ID-bound, externally supplied evidence; no eligibility inferred from fitted calls."""
from hashlib import sha256
import json
from pathlib import Path

from . import _identifier


def retained_digest(ids):
    """Bind even a count-only certificate to the original set, independent of order."""
    return sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate clonal evidence field or mutation ID")
    return result


def _names(values, name):
    if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
        raise ValueError(f"{name} must be a list of identifiers")
    ids = {_identifier(x, name=name) for x in values}
    if len(ids) != len(values):
        raise ValueError(f"Duplicate {name}")
    return ids


def _fields(doc, expected):
    if set(doc) != expected:
        raise ValueError(f"Missing or unexpected clonal evidence fields: {sorted(set(doc) ^ expected)}")


def load_evidence(path, data, ids, research):
    """Require an exact single-region target. Missing evidence cannot enable research."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw, object_pairs_hook=_unique)
    common = {"schema", "mode", "tumor_id", "region_id", "retained_sha256", "evidence_source"}
    if not isinstance(doc, dict) or not common <= doc.keys() or doc["schema"] != "clipp2.clonal-count.v1":
        raise ValueError("Expected a clipp2.clonal-count.v1 evidence object")
    if (data.tumor_id != doc["tumor_id"] or data.region_ids != (doc["region_id"],)
            or retained_digest(ids) != doc["retained_sha256"]):
        raise ValueError("Clonal evidence does not match the tumor, single region or retained IDs")
    if not isinstance(doc["evidence_source"], str):
        raise ValueError("Missing evidence source")
    _identifier(doc["evidence_source"], name="evidence_source")
    if research is None:
        field = "clonal_ids" if "clonal_ids" in doc else "count_lower"
        _fields(doc, common | {"deterministic", field})
        if doc["mode"] != "strict" or doc["deterministic"] is not True:
            raise ValueError("Strict evidence requires a deterministic clonal certificate")
        if field == "clonal_ids":
            names = _names(doc[field], field)
            if not names.issubset(ids):
                raise ValueError("Clonal evidence includes non-retained IDs")
            doc["count_lower"] = len(names)
        if type(doc["count_lower"]) is not int or not 0 <= doc["count_lower"] <= len(ids):
            raise ValueError("Invalid certified clonal count")
    else:
        if doc["mode"] != "gain_research":
            raise ValueError("Research evaluation requires a gain_research manifest")
        fields = {"segment_ids", "gain_history", "independent_of_counts", "prespecified",
                  "purity_range", "observation_model", "exceptions", "alpha", "independent_loci"}
        if doc.get("independent_loci") is True:
            fields.add("tau")
        if doc.get("observation_model") == "fresh_binomial":
            fields.update(("fresh_counts", "independent_reads"))
        elif doc.get("observation_model") == "alt_threshold_binomial" or "caller_min_alt" in doc:
            fields.add("caller_min_alt")
        _fields(doc, common | fields)
        doc["segment_ids"] = _names(doc["segment_ids"], "segment_ids")
        if type(doc["independent_loci"]) is not bool:
            raise ValueError("independent_loci must be a boolean")
        for key in ("alpha", "tau"):
            if key in doc and (type(doc[key]) not in (int, float) or not 0 < doc[key] < 1):
                raise ValueError(f"{key} must be a probability strictly between zero and one")
        interval = doc["purity_range"]
        if (not isinstance(interval, list) or len(interval) != 2
                or not all(type(p) in (int, float) for p in interval)
                or not 0 < interval[0] <= data.purity[0, 0] <= interval[1] <= 1):
            raise ValueError("purity_range must enclose input purity within (0,1]")
        for key in ("exceptions", "caller_min_alt"):
            if key in doc and (type(doc[key]) is not int or doc[key] < 0):
                raise ValueError(f"{key} must be a nonnegative integer")
    doc["manifest_sha256"] = sha256(raw).hexdigest()
    return doc
