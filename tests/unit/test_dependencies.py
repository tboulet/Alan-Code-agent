"""Dependency pins that protect installs."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _requirement(name):
    deps = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    return next(Requirement(d) for d in deps if Requirement(d).name == name)


def test_malicious_litellm_releases_cannot_be_installed():
    """OSV MAL-2026-2144: litellm 1.82.7 and 1.82.8 were compromised releases."""
    spec = _requirement("litellm").specifier
    assert not spec.contains("1.82.7") and not spec.contains("1.82.8")
    assert spec.contains("1.82.6") and spec.contains("1.83.8")


def test_litellm_1_107_cannot_be_installed():
    """litellm 1.107.0 ships cook.pth, run at every Python start, which
    imports a zlib/base64 decode-and-exec payload."""
    spec = _requirement("litellm").specifier
    assert not spec.contains("1.107.0")


def test_litellm_1_106_cannot_be_installed():
    """litellm 1.106 imports the optional mcp package on every call with
    tools, so without it no agent request can be sent."""
    spec = _requirement("litellm").specifier
    assert not spec.contains("1.106.0") and not spec.contains("1.106.12")
    assert spec.contains("1.105.7")


def test_fastapi_that_fails_with_current_opentelemetry_cannot_be_installed():
    """fastapi 0.165.1 answers 500 to every request with opentelemetry-api 1.46."""
    spec = _requirement("fastapi").specifier
    assert not spec.contains("0.165.1")
    assert spec.contains("0.165.2")
