"""Permutation regressions on 9f8ab52 with the candidate. Run with pytest."""
import csv
from itertools import permutations

import numpy as np
import pytest

from CliPP2 import FitConfig, load_tumor_txt, run_workflow
from CliPP2.io.data import prepare_fit
from CliPP2.io.tumor_txt import SCHEMA_COLUMNS
from CliPP2.kernel import distance_set as dts


def geometry(y, m, axes, cap):
    x, b = y[:, axes], m[:, axes]
    path = dts.dts_path(x, b, cap)
    inv = np.argsort(axes)
    items = []
    for k in range(1, cap+1):
        seed = path.free_seed(k)
        items.append(None if seed is None else seed[:, inv].tobytes())
        p = path.partition(k)
        dts.validate_projection(x, b, p)
        items.append((p.labels.tobytes(), p.centers[:, inv].tobytes(),
                      p.support[:, inv].tobytes(), p.counts.tobytes(), p.sse))
    return items, path.diagnostics, path.failures


@pytest.mark.parametrize('r', [2, 3, 4])
def test_every_order(r):
    rng = np.random.default_rng(700+r)
    y = rng.integers(0, 42, (11,r))/30
    m = rng.random(y.shape) > .2
    m[~m.any(axis=1),0] = True
    y[~m] = np.nan
    base = geometry(y, m, list(range(r)), 3)
    for a in permutations(range(r)):
        assert geometry(y, m, a, 3) == base


def test_free_midpoint_and_scalar_roundoff():
    y = np.array([[1., 1.], [.75, .25], [.25, .75], [.5, .5]])
    t = np.array([[0., 1.-2**-27, 1.-2**-27, 1.-2**-27]])
    for v in [y, t]:
        m = np.ones_like(v, dtype=bool)
        assert geometry(v, m, list(range(v.shape[1])), min(3,len(v))) == geometry(
            v, m, list(reversed(range(v.shape[1]))), min(3,len(v)))
    z = [dts.project(v, np.ones_like(v, bool), v[:3]).labels.tolist() for v in [y,y[:,::-1]]]
    assert z[0] == z[1] and z[0][0] == 0 and z[0][3] != 0


def test_projection_replay_identical_regions():
    y = np.repeat(np.array([.0625, .375, .4375, .5, .75])[:, None], 2, axis=1)
    mask = np.ones_like(y, bool)
    c = np.array([[1, 1], [.125, 0], [.6875, .8125], [.625, .375], [.25, .5]])
    expected = dts.project(y, mask, c)
    for ix in permutations(range(len(c))):
        axes = [1, 0]
        part = dts.project(y, mask, c[list(ix)][:, axes])
        replay = dts.project(y, mask, part.centers)
        for p in (part, replay):
            np.testing.assert_array_equal(p.labels, expected.labels)
            np.testing.assert_array_equal(p.centers[:, axes], expected.centers)
            assert p.sse == expected.sse


def tsv_output(folder, physical):
    inv = np.argsort(physical)
    result = []
    for path in sorted(folder.glob('*.tsv')):
        with path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter='\t'))
        if 'region_id' in rows[0]:
            result.append(sorted((r['mutation_id'],int(inv[int(r['region_id'][1:])]),r['phi'],
                                  r['multiplicity_call']) for r in rows))
        else:
            result.append([(r.get('mutation_id'),r['cluster_label'],r.get('cluster_size'),
                            tuple(r['phi_r'+str(j)] for j in physical)) for r in rows])
    assert len(result) == 3
    return result


def run_case(t, alt, depth, names, cap, missing=(), excluded=()):
    a = np.asarray(alt)
    d = np.broadcast_to(depth, a.shape)
    src = t / 'T.tsv'
    data = []
    for (i,j), x in np.ndenumerate(a):
        data.append([f'm{i:04}',f'r{names[j]}',x,d[i,j]-x,int((i,j) not in missing),
                     .6,'s',1,1,1,1,int((i,j) in excluded)])
    with src.open('w', newline='') as s:
        w = csv.writer(s, delimiter='\t')
        w.writerow((*SCHEMA_COLUMNS,'input_excluded'))
        w.writerows(reversed(data) if names[0] else data)
    folder = t / ('out'+''.join(map(str,names)))
    events = []
    f = run_workflow(src, folder, FitConfig(cap, cpu_threads=1), progress_callback=events.append)
    x = prepare_fit(load_tumor_txt(src))
    p = f.partition
    dts.validate_projection(x.raw_ccf, x.informative, p)
    assert list(f.region_ids) == sorted(f.region_ids)
    assert f.diagnostics['projections'][f.order.k]['sse'] == p.sse
    assert f.summary['dts_sse'] == p.sse
    ix = list(names)
    aligned = [arr[:,ix].tobytes() for arr in [p.centers,p.support,f.informative,f.input_excluded,
            f.fixed_multiplicity,f.diagnostics['measured_support'],f.diagnostics['imputed_support']]]
    ids = {f'r{j}':i for i,j in enumerate(names)}
    disc = {k:sorted(tuple(sorted(ids[r] for r in group)) for group in components)
            for k,components in f.diagnostics['disconnected_regions'].items()}
    medians = {ids[r]:v for r,v in f.diagnostics['reads']['regional_medians'].items()}
    return (f.order.k, f.order.status, p.sse, p.counts.tolist(), p.labels.tolist(),
            f.order.rows[f.order.k-1]['bic'], aligned, events, disc, medians,
            f.diagnostics['projections'], f.diagnostics['projection_failures'], tsv_output(folder,names))


@pytest.mark.parametrize('a,d,cap,k,loss,bic', [
    ([[16,35],[30,34],[23,27],[18,11],[33,18]],100,20,3,.235,78.071565),
    ([[120,120],[90,30],[30,90],[60,60]],400,3,3,.0625,82.111788),
    ([[4,22],[11,6],[21,13],[5,22],[29,1]],[[16,88],[110,60],[84,52],[50,88],[116,10]],
     20,3,.2361111111111111,62.395044),
    ([[14,28],[42,25],[12,28],[12,4],[12,12],[10,12]],[[140,140],[140,100],[60,140],
     [40,40],[60,40],[40,40]],20,3,.2222222222222222,79.595897),
])
def test_witnesses(tmp_path,a,d,cap,k,loss,bic):
    ab = run_case(tmp_path,a,d,(0,1),cap)
    assert ab == run_case(tmp_path,a,d,(1,0),cap)
    assert ab[0] == k and ab[2] == pytest.approx(loss)
    assert ab[5] == pytest.approx(bic,abs=1.e-6,rel=0.)


def test_equal_geometry_different_depths_and_identical_columns(tmp_path):
    v = np.array([30,30,26,14,12,11,9])
    a = np.column_stack((v,2*v,v))
    runs = [run_case(tmp_path,a,[100,200,100],s,3) for s in permutations(range(3))]
    assert all(x == runs[0] for x in runs)


def test_masked_with_aligned_reports(tmp_path):
    a = [[30,30,30],[30,30,30],[9,0,12],[9,0,12],[9,5,0],[9,4,14]]
    d = np.full((6,3),100)
    d[2,1] = d[3,1] = d[4,2] = 0
    runs = [run_case(tmp_path,a,d,s,3,missing={(2,1)},excluded={(5,2)}) for s in permutations(range(3))]
    assert all(x == runs[0] for x in runs)
