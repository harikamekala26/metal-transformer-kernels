import pytest

from mtk.tuning import DEFAULT, Dispatcher, candidates, save_database, valid, winner


def test_search_respects_shape_and_hardware_limits():
    rows = list(candidates(64, 7, 3., 12., 64))
    assert rows and all(valid(c, 64, 7, 64) for c in rows)
    assert all(c['width'] <= 2 and c['splits'] <= 4 for c in rows)
    assert not valid(dict(DEFAULT, width=4), 64, 4096)


def test_winner_and_persistence(tmp_path):
    rows = [dict(config=DEFAULT, passed=False, median_ms=.1),
            dict(config=dict(DEFAULT, splits=2), passed=True, median_ms=1.1)]
    assert winner(rows, 128, 512)['splits'] == 2
    with pytest.raises(ValueError):
        winner(rows[:1], 128, 512)
    db = tmp_path / 'nested' / 'tuned.json'
    save_database(db, {'example': rows[1]['config']})
    assert Dispatcher(db).entries['example']['splits'] == 2


@pytest.mark.gpu
def test_dispatch_matches_reference_with_invalid_and_matched_entry(tmp_path, monkeypatch):
    mx = pytest.importorskip('mlx.core', exc_type=ImportError)
    import mtk.dense as kernels
    from mtk.reference import sdpa
    from mtk.tuning import workload

    q = mx.random.normal((1, 8, 1, 64))
    k = mx.random.normal((1, 2, 31, 64))
    v = mx.random.normal(k.shape)
    key = workload(q, k, True)
    used = []
    original = kernels.dense

    def recorder(*args, **kwargs):
        used.append(kwargs['splits'])
        return original(*args, **kwargs)

    monkeypatch.setattr(kernels, 'dense', recorder)
    dispatch = Dispatcher(tmp_path / 'absent')
    for config in [dict(DEFAULT,splits=4),dict(DEFAULT,splits=42)]:
        dispatch.entries[key] = config
        out = dispatch(q,k,v)
        assert mx.allclose(out,sdpa(q,k,v),atol=1e-5,rtol=1e-5).item()
    assert used == [4,1]
