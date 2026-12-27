"""Compare the exported backends with the same Python trajectory for each bundled example."""

import numpy as np
import pytest

import peslite
from conftest import EXAMPLES
from test_cpp_export import _compiler
from test_cpp_parameters import _table
from test_native_cache import require_wasm

pytestmark = [pytest.mark.long, pytest.mark.serial]


@pytest.fixture(scope="module", params=sorted(EXAMPLES.glob("*.pes")), ids=lambda path: path.stem)
def trajectory(request, tmp_path_factory):
    params = peslite.load(request.param)
    end = params.simulation.t_end
    last = max((event.t for event in params.events.values() if event.t <= end), default=0.0)
    params = params.replace(**{
        "simulation.t_end": min(end, last + 0.02),
        "simulation.output.precision": 17,
        "simulation.progress.enable": False,
    })
    directory = tmp_path_factory.mktemp(request.param.stem)
    peslite.Simulation(params).run(out_dir=directory)
    return params, directory


@pytest.mark.parametrize("target", ["cpp", "wasm"])
def test_exported_trajectory(target, trajectory, tmp_path):
    assert_exported_trajectory(*trajectory, tmp_path, target)


def assert_exported_trajectory(params, expected, directory, target="cpp"):
    """Compare an exported run with the recorded Python trajectory for the same case."""
    if target == "wasm":
        require_wasm()
    elif _compiler() is None:
        pytest.skip("a C++17 compiler is required")
    actual = directory / "output"
    peslite.export(params, target, directory).build().run(actual).check_returncode()
    files = sorted(path.name for path in expected.glob("*.csv"))
    assert files and files == sorted(path.name for path in actual.glob("*.csv"))
    for name in files:
        fields, reference = _table(expected / name)
        exported, values = _table(actual / name)
        assert fields == exported and values.shape == reference.shape, name
        for field, a, b in zip(fields, reference.T, values.T):
            if field.endswith((".iterations", ".evaluations")):
                continue
            scale = np.max(np.abs(a[np.isfinite(a)]), initial=0.0)
            tolerance = 1e-12 if field == "t" else 1e-11 + 1e-7 * scale
            np.testing.assert_allclose(b, a, rtol=0, atol=tolerance, err_msg=f"{name}: {field}")
