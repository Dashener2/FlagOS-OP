# Dashener2 2026-12-04-fix: 真武810E（thead-ppu）适配、C2 验证与证据整理。
# # Dashener2 <dashen272@outlook.com>
"""Common scatter_ entry loads only the selected platform runtime."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ops.scatter_.register import _SPECS, supported_platforms  # noqa: E402


def _run(code):
    return subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=60)


def test_import_does_not_load_platform_runtimes():
    code = (
        "import json, sys\n"
        "import ops.scatter_\n"
        "print(json.dumps(sorted(m for m in "
        "('triton', 'torch_npu', 'torch_xmlir') if m in sys.modules)))\n"
    )
    p = _run(code)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout.strip()) == []


def test_platforms_map_to_distinct_kernel_modules():
    modules = {plat: _SPECS[plat][0] for plat in supported_platforms()}
    assert modules["p800-kunlunxin"] == "p800_kunlunxin"
    assert modules["ascend910"] == "ascend910"
    assert modules["thead-ppu"] == "thead_ppu"
    assert len(set(modules.values())) == 3


@pytest.mark.parametrize("platform,expected", [
    ("p800-kunlunxin", "p800_kunlunxin"),
    ("ascend910", "ascend910"),
    ("thead-ppu", "thead_ppu"),
])
def test_selecting_platform_loads_only_that_backend(platform, expected):
    code = (
        "import json, sys\n"
        "from ops.scatter_.register import _kernel_module\n"
        f"_kernel_module({platform!r})\n"
        "print(json.dumps({\n"
        "  'kernels': sorted(m.rsplit('.', 1)[-1] for m in sys.modules\n"
        "                    if m.startswith('ops.scatter_.kernel.')),\n"
        "  'torch_npu': 'torch_npu' in sys.modules,\n"
        "  'torch_xmlir': 'torch_xmlir' in sys.modules,\n"
        "}))\n"
    )
    p = _run(code)
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout.strip())
    assert data["kernels"] == [expected]
    assert data["torch_npu"] is False
    assert data["torch_xmlir"] is False


def test_register_rejects_unknown_platform():
    from ops.scatter_.register import register_a1
    with pytest.raises(ValueError, match="unsupported platform"):
        register_a1(platform="not-a-platform")
