"""Schema / loader tests for the v0.4 continuous replay dump (Phase 29)."""

from __future__ import annotations

import numpy as np
import pytest

from eggs_proto.continuous_replay import (
    SCHEMA_VERSION,
    dump_candidates,
    load_dump,
    save_dump,
    validate_dump,
    write_schema_markdown,
)
from eggs_proto.continuous_types import ContinuousScene, continuous_rays, make_continuous


def _scene(n: int = 3) -> ContinuousScene:
    prims = [
        make_continuous([0.02 * i, 0.0, 2.0 + 0.01 * i], [0.1 * i, 0.0, 1.0],
                        0.05, 0.045, [1e-4, 1e-2, 5e-2][i % 3], 0.7, [0.8, 0.2, 0.1], i)
        for i in range(n)
    ]
    return ContinuousScene(prims, rays=continuous_rays(4, half_angle=0.05, seed=0))


def test_template_and_schema_are_valid(tmp_path) -> None:
    template = ContinuousScene(name="zero")
    path = save_dump(template, tmp_path / "template.npz")
    assert validate_dump(path) == []
    schema = write_schema_markdown(tmp_path / "schema.md")
    text = schema.read_text(encoding="utf-8")
    assert SCHEMA_VERSION in text
    assert "integrated_density" in text and "thickness" in text


def test_roundtrip_preserves_primitives(tmp_path) -> None:
    scene = _scene()
    path = save_dump(scene, tmp_path / "dump.npz", source="unit-test")
    assert validate_dump(path) == []
    loaded = load_dump(path)
    assert loaded.n_primitives == scene.n_primitives
    assert len(loaded.rays) == len(scene.rays)
    for a, b in zip(scene.primitives, loaded.primitives):
        np.testing.assert_allclose(a.center, b.center, atol=1e-12)
        np.testing.assert_allclose(a.normal, b.normal, atol=1e-12)
        np.testing.assert_allclose(a.thickness, b.thickness, rtol=1e-12)
        np.testing.assert_allclose(a.integrated_density, b.integrated_density, rtol=1e-12)
        np.testing.assert_allclose(a.color, b.color, atol=1e-12)
        assert a.primitive_id == b.primitive_id
    for a, b in zip(scene.rays, loaded.rays):
        np.testing.assert_allclose(a.origin, b.origin, atol=1e-12)
        np.testing.assert_allclose(a.direction, b.direction, atol=1e-12)


def test_validation_reports_violations(tmp_path) -> None:
    scene = _scene(2)
    path = save_dump(scene, tmp_path / "dump.npz")
    data = dict(np.load(path, allow_pickle=True))
    data["thickness"] = np.asarray([0.0, 1e-3], dtype=np.float64)
    errors = validate_dump(data)
    assert any("thickness" in e for e in errors)

    data = dict(np.load(path, allow_pickle=True))
    data["scale_u"] = np.asarray([-0.01, 0.05], dtype=np.float64)
    assert any("scale_u" in e for e in validate_dump(data))

    data = dict(np.load(path, allow_pickle=True))
    t = np.asarray(data["tangent_u"], dtype=np.float64)
    data["tangent_u"] = t * 1.1  # breaks unit length
    assert any("unit length" in e for e in validate_dump(data))

    data = dict(np.load(path, allow_pickle=True))
    data.pop("center")
    assert any("missing required array" in e for e in validate_dump(data))


def test_loader_rejects_invalid_dump(tmp_path) -> None:
    scene = _scene(1)
    path = save_dump(scene, tmp_path / "dump.npz")
    data = dict(np.load(path, allow_pickle=True))
    data["color"] = np.asarray([[1.4, 0.2, 0.1]], dtype=np.float64)
    broken = tmp_path / "broken.npz"
    np.savez_compressed(broken, **data)
    with pytest.raises(ValueError):
        load_dump(broken)
    # non-strict loading still returns the geometry
    assert load_dump(broken, strict=False).n_primitives == 1


def test_dump_candidates_resolution(tmp_path) -> None:
    save_dump(_scene(1), tmp_path / "a.npz")
    (tmp_path / "dumps").mkdir()
    save_dump(_scene(1), tmp_path / "dumps" / "b.npz")
    found = dump_candidates(["*.npz", "dumps/*.npz"], tmp_path)
    assert {p.name for p in found} == {"a.npz", "b.npz"}
    assert dump_candidates(["*.npz"], tmp_path / "missing") == []
