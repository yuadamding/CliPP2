"""Small, deterministic end-to-end checks for the single reporting path."""
import csv
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from CliPP2 import FitConfig, ProjectionError, cli, load_tumor_txt, run_workflow
from CliPP2.io import clonal_reporting as writer
from CliPP2.io.data import _regional_calls
from CliPP2.io.tumor_txt import SCHEMA_COLUMNS
from CliPP2.kernel.clonal_search import Order, SelectionUnresolved

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/tumor"


def _write(path, rows):
    with path.open("x", newline="") as file:
        table = csv.writer(file, delimiter="\t")
        table.writerow((*SCHEMA_COLUMNS, "input_excluded"))
        table.writerows(rows)
    return path


def _fixture(tmp_path, rows, haploid=False, scale=1):
    return _write(tmp_path / "fixture.tsv", (
        (f"m{i:03}", f"r{j}", a*scale, (100-a)*scale, 1, 1 if haploid else .6, "s", 1, 1,
         1, int(not haploid), 0)
        for i, row in enumerate(rows) for j, a in enumerate(row)))


@pytest.mark.parametrize("rows,cap,sizes,loss,status", [
    ([(28, 28)]*98 + [(30, 30), (30, 29)], 2, [2, 98], 1/900, "selected"),
    ([(30, 30)]*20 + [(30, 12), (12, 30)]*40, 3, [20, 40, 40], 0, "selected"),
    ([(27,)]*100, 2, [0, 100], 0, "selected"),
    ([(100,), (99,)] + [(10,)]*3, 2, [2, 3], .0001, "selected"),
    ([(30,)]*100, 2, [100], 0, "k1_certified"),
    ([(30,), (12,)], 1, [2], .36, "restricted_k1"),
])
def test_controls(tmp_path, rows, cap, sizes, loss, status):
    src = _fixture(tmp_path, rows, haploid=rows[0] == (100,))
    result = run_workflow(src, tmp_path / "out", FitConfig(cap))
    assert result.order.status == status
    assert result.partition.counts.tolist() == sizes
    assert result.partition.sse == pytest.approx(loss)
    assert result.summary["occupied_k"] == np.count_nonzero(sizes)
    assert result.summary["fraction_outside_reference"] == sum(sizes[1:]) / len(rows)


def test_reducible_overshoot_start(tmp_path):
    pairs = [(108, 87)]*80 + [(72, 90)]*20
    src = _write(tmp_path / "joint100.tsv", (
        (f"m{i:03}", f"r{j}", a, 300-a, 1, .6, "s", 1, 1, 1, 1, 0)
        for i, row in enumerate(pairs) for j, a in enumerate(row)))
    result = run_workflow(src, tmp_path / "out", FitConfig(2))
    assert result.order.k == 2
    assert result.order.rows[1]["bic"] == pytest.approx(1711.340487717, abs=1e-7)
    assert result.partition.labels.tolist() == [0]*80 + [1]*20
    np.testing.assert_allclose(result.partition.centers, [[1., 1.], [.8, 1.]])
    assert result.partition.sse == pytest.approx(3.28888888888889)


def test_example_formats(tmp_path):
    data = load_tumor_txt(EXAMPLE)
    plain = _write(tmp_path / "tumor.tsv", (
        (mutation, region, a, 100-a if measured else 0, int(measured), data.purity[i, j],
         mutation, 1, 1, data.major_cn[i, j], data.minor_cn[i, j], 0)
        for j, region in reversed(list(enumerate(data.region_ids)))
        for i, mutation in reversed(list(enumerate(data.mutation_ids)))
        for a, measured in [(data.alt_counts[i, j], data.measured[i, j])]))
    compressed = tmp_path / "tumor.tsv.gz"
    compressed.write_bytes(gzip.compress(plain.read_bytes()))
    outputs = []
    for index, source in enumerate((EXAMPLE, plain, compressed)):
        parsed = load_tumor_txt(source)
        for field in ("mutation_ids", "region_ids", "informative", "measured", "fixed_multiplicity", "raw_ccf"):
            np.testing.assert_array_equal(getattr(parsed, field), getattr(data, field))
        out = tmp_path / str(index)
        result = run_workflow(source, out)
        doc = json.loads(result.diagnostics_json())
        assert doc["schema"] == 21 and doc["selected_k"] == 4 and doc["hard_counts"] == [1, 2, 1, 2]
        assert result.partition.labels.tolist() == [3, 3, 2, 1, 1, 0]
        np.testing.assert_allclose(result.partition.centers, [[1, 1], [.88, .75], [4/15, 0], [13/60, .325]])
        assert doc["reads"]["imputed_pairs"] == 1 and doc["imputed_support"][2] == [0, 1]
        assert doc["dts_sse"] == pytest.approx(.03405)
        assert doc["fraction_outside_reference"] == 5/6
        assert doc["bic_curve"][3]["bic"] == pytest.approx(80.0199297013, abs=1e-8)
        assert not {"working_centers", "package_sha256"} & doc.keys()
        outputs.append({p.name: p.read_bytes() for p in out.iterdir()})
        assert set(outputs[-1]) == {"tumor_" + suffix for suffix in writer.OUTPUT_SUFFIXES}
    assert outputs[0] == outputs[1] == outputs[2]


@pytest.mark.parametrize("region,counts,bic", [("region1", [3, 3], 38.062252), ("region2", [1, 2, 2], 39.332784)])
def test_single_region(tmp_path, region, counts, bic):
    fit = run_workflow(EXAMPLE / region, tmp_path / "out")
    assert fit.partition.counts.tolist() == counts
    assert fit.order.rows[fit.order.k-1]["bic"] == pytest.approx(bic, abs=1e-6)


def test_preprocessing():
    def calls(a, d, major, minor, purity):
        return _regional_calls(*[np.array(x, float) for x in (a, d, major, minor)], purity)

    m, _, y = calls([3, 5], [8, 8], [4, 4], [0, 0], 1.)
    assert m.tolist() == [2, 2] and y.tolist() == [.75, 1.25]
    _, failed, _ = calls([75, 76, 0], [100]*3, [1]*3, [1]*3, .6)
    assert failed.tolist() == [False, True, True]
    for d in (1, 10**14):
        _, _, y = calls([5*d, 6*d], [15*d, 18*d], [1, 1], [1, 1], .70)
        assert y[0] == y[1] == 20/21


def test_masks_and_support(tmp_path, monkeypatch):
    rows = [(f"m{i}", f"r{j}", a, d-a, int(seen), .6, "s", 1, 1, 1, 1, excluded)
            for i, pair in enumerate([
                [(30, 100, 1, 0), (0, 100, 1, 1)], [(0, 0, 1, 0), (6, 101, 1, 0)],
                [(6, 100, 1, 0), (0, 0, 0, 0)], [(30, 100, 1, 0), (0, 100, 1, 0)],
                [(0, 0, 1, 0), (6, 100, 1, 0)]])
            for j, (a, d, seen, excluded) in enumerate(pair)]
    src = _write(tmp_path / "mask.tsv", rows)
    data = load_tumor_txt(src)
    assert data.total_counts[2, 1] == 101 and data.raw_ccf[2, 1] == 0
    assert data.informative.tolist() == [[1, 0], [0, 1], [1, 1], [0, 0], [0, 1]]
    monkeypatch.setattr("CliPP2.workflow.select_order", lambda *_: Order(2, "selected", ()))
    out = tmp_path / "masked"
    result = run_workflow(src, out, FitConfig(2))
    assert result.mutation_ids == ("m0", "m1", "m2", "m4")
    assert result.diagnostics["disconnected_regions"][1] == (("r0",), ("r1",))
    long = (out / "mask_mutation_region_multiplicity.tsv").read_text().splitlines()
    assert "mask\tm0\tr1\tNA\tNA" in long
    assert "mask\tm1\tr0\tNA\tNA" in long
    assert any(line.startswith("mask\tm2\tr1\t") and line.endswith("\tNA") for line in long)
    # Without m2 the free center has no support in r0, even with measured depth zero.
    src = _write(tmp_path / "partial.tsv", [r for r in rows if r[0] != "m2"])
    run_workflow(src, tmp_path / "subset", FitConfig(2))
    assert "\t1\t2\tNA\t" in (tmp_path / "subset/partial_cluster_centers.tsv").read_text()


def test_integer_handoff(tmp_path, monkeypatch):
    def choose(model, cap, seed, callback):
        seed(2)[:] = 1.  # A hostile initializer must not corrupt the projection.
        return Order(2, "selected", ())

    monkeypatch.setattr("CliPP2.workflow.select_order", choose)
    for scale in (1, 4):
        src = tmp_path / str(scale)
        src.mkdir()
        inp = _fixture(src, [(12,), (45,), (18,)], scale=scale)
        result = run_workflow(inp, src / "out", FitConfig(2))
        assert result.partition.labels.tolist() == [1, 0, 1]
        np.testing.assert_allclose(result.partition.centers[:, 0], [1., .5])


def test_publication_rollback(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_workflow(EXAMPLE, out)
    assert not list(out.iterdir())
    link = writer.os.link

    def fail(src, dst):
        if "centers" in dst.name:
            raise OSError("injected")
        link(src, dst)

    monkeypatch.setattr(writer.os, "link", fail)
    with pytest.raises(OSError, match="injected"):
        run_workflow(EXAMPLE, tmp_path / "failed", FitConfig(1))
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("operation,error", [("CliPP2.workflow.select_order", SelectionUnresolved("unresolved_k1", "test")),
                                             ("CliPP2.workflow.validate_projection", ProjectionError("test"))])
def test_unresolved(tmp_path, monkeypatch, capsys, operation, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(operation, fail)
    args = ["fit", "--input-dir", str(EXAMPLE), "--output-dir", str(tmp_path / "out"), "--diagnostics-json"]
    assert cli.main(args) == 3
    assert json.loads(capsys.readouterr().out)["reason"] == "test"
    assert not list(tmp_path.iterdir())


def test_missing_cn(tmp_path):
    source = EXAMPLE / "region1"
    for filename in ("snv.txt", "purity.txt"):
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    header = (source / "cna.txt").read_text().splitlines()[0]
    (tmp_path / "cna.txt").write_text(header + "\n")
    with pytest.raises(ValueError, match="missing CN"):
        load_tumor_txt(tmp_path)


def test_canonical_identity_and_state(tmp_path):
    src = tmp_path / "unrelated.tsv"
    header = "\t".join((*SCHEMA_COLUMNS, "tumor_id", "extra"))
    row = "a\tr\t15\t85\t1\t0.6\ts\t1\t1\t1\t1\ttest\tmetadata"

    def write(second, meta=""):
        src.write_text(f"{meta}{header}\n{row}\n{second}\n")
        return load_tumor_txt(src)

    other = "b" + row[1:]
    assert write(other).tumor_id == "test"
    assert write(other, "##tumor_id=test\n").tumor_id == "test"
    with pytest.raises(ValueError, match="tumor_id"):
        write(other.replace("test", "different"))
    with pytest.raises(ValueError, match="tumor_id"):
        write(other, "##tumor_id=different\n")
    with pytest.raises(ValueError, match="tumor_id"):
        write(other, "##Tumor_ID=different\n")
    with pytest.raises(ValueError, match="safe"):
        write(other.replace("test", "../test"))
    with pytest.raises(ValueError, match="CN state"):
        write(other.replace("\ts\t1", "\ts\t2"))


@pytest.mark.parametrize("file,field", [
    ("snv", "normal_cn"), ("snv", "mapping_genuine"), ("snv", "cn_state_fraction"),
    ("cna", "count_observed"), ("cna", "input_excluded"),
])
def test_misplaced_controls(tmp_path, file, field):
    region = shutil.copytree(EXAMPLE / "region1", tmp_path / "r")
    path = region / (file + ".txt")
    header, *rows = path.read_text().splitlines()
    path.write_text(header + "\t" + field + "\n" + "".join(row + "\t1\n" for row in rows))
    with pytest.raises(ValueError, match="misplaced"):
        load_tumor_txt(region)


def test_invalid_unused_interval(tmp_path):
    region = shutil.copytree(EXAMPLE / "region1", tmp_path / "r")
    with (region / "cna.txt").open("a") as out:
        out.write("2\t1\t500\t0\t0\t0\t2\n")
    with pytest.raises(ValueError, match="positive major_cn"):
        load_tumor_txt(region)


def test_singleton_requires_explicit_restriction(tmp_path, capsys):
    src = _fixture(tmp_path, [(6,)])
    events = []
    out = tmp_path / "out"
    with pytest.raises(SelectionUnresolved, match="at least two"):
        run_workflow(src, out, FitConfig(device="cuda"), progress_callback=events.append)
    assert events == [dict(operation="bic_final", provisional=False, selection_status="insufficient_n",
                           selected_k=None, bic_curve=())]
    args = ["fit", "--input-file", str(src), "--output-dir", str(out), "--diagnostics-json"]
    assert cli.main(args) == 3 and not out.exists()
    assert json.loads(capsys.readouterr().out)["selection_status"] == "insufficient_n"
    assert cli.main([*args, "--max-clusters", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["selection_status"] == "restricted_k1"


@pytest.mark.parametrize("seen,depth,n,counts", [
    (1, 100, 20, [20]), (0, 0, 40, [20, 20]), (1, 0, 40, [40]),
])
def test_zero_alt_policy(tmp_path, seen, depth, n, counts):
    src = _write(tmp_path / "zero.tsv", (
        (str(i), region, a, d-a, observed, .6, "s", 1, 1, 1, 1, 0)
        for i in range(40) for region in ("a", "b")
        for a, d, observed in [(30, 100, 1) if region == "a" or i < 20 else (0, depth, seen)]))
    result = run_workflow(src, tmp_path / "out", FitConfig(2))
    assert result.summary["retained_mutations"] == n
    assert result.partition.counts.tolist() == counts
    assert result.diagnostics["reads"]["policy"] == "zero_alt"
    assert result.diagnostics["reads"]["imputed_pairs"] == (0 if seen else 20)


def test_empty_evidence(tmp_path):
    with pytest.raises(ValueError, match="No informative"):
        run_workflow(_fixture(tmp_path, [(0,), (0,)]), tmp_path / "out")
    src = _write(tmp_path / "partial.tsv", (
        (str(i), str(j), a, 100-a, 1, .6, "s", 1, 1, 1, 1, j)
        for i, a in enumerate([12, 18]) for j in range(2)))
    with pytest.raises(ValueError, match="Regions have no informative"):
        run_workflow(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("filename", ["snv.txt", "cna.txt"])
@pytest.mark.parametrize("key,bad", [("tumor_id", "Other"), ("sample_id", "other"), ("purity", "0.3")])
def test_bundle_metadata(tmp_path, filename, key, bad):
    root = shutil.copytree(EXAMPLE, tmp_path / "T")
    path = root / "region1" / filename
    header, *rows = path.read_text().splitlines()

    good = {"tumor_id": "T", "sample_id": "region1", "purity": "0.60"}[key]
    lines = [header+"\t"+key, *(x+"\t"+good for x in rows)]
    path.write_text("\n".join(lines)+"\n")
    assert load_tumor_txt(root).tumor_id == "T"
    lines[-1] = rows[-1]+"\t"+bad
    path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match=key):
        load_tumor_txt(root)


@pytest.mark.parametrize("field,good", [("major_cn", 1), ("minor_cn", 1), ("total_cn", 2)])
def test_canonical_cn_aliases(tmp_path, field, good):
    src = _fixture(tmp_path, [(30,), (20,)])
    header, *rows = src.read_text().splitlines()
    lines = [header+"\t"+field, *(f"{x}\t{good}" for x in rows)]
    src.write_text("\n".join(lines)+"\n")
    assert load_tumor_txt(src).mutation_ids == ("m000", "m001")
    lines[-1] = rows[-1]+"\t4"
    src.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError, match=field):
        load_tumor_txt(src)


@pytest.mark.parametrize("field", ["allele_a_cn", "allele_b_cn"])
def test_bundle_cn_aliases(tmp_path, field):
    bundle = shutil.copytree(EXAMPLE, tmp_path / "T")
    path = bundle / "region1" / "cna.txt"
    header, *rows = path.read_text().splitlines()
    path.write_text("\n".join([header+"\t"+field, *(x+"\t4" for x in rows)])+"\n")
    with pytest.raises(ValueError, match=field):
        load_tumor_txt(bundle)
