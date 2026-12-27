from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

import slipstream
from slipstream import cli, paths

ROOT = Path(__file__).parents[1]


def test_where_prints_the_save_folder(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--where"]) == 0
    assert capsys.readouterr().out.strip() == str(paths.home()) == str(home)


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert slipstream.__version__ in capsys.readouterr().out


def test_without_a_terminal_it_explains(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 1
    assert "terminal" in capsys.readouterr().out


def test_bench_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--bench"]) == 0
    assert "400 x 160" in capsys.readouterr().out


def test_package_settings() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert data["scripts"] == {"slipstream": "slipstream.cli:main"}
    assert data["version"] == slipstream.__version__


def test_readme_opens_with_install_and_launch() -> None:
    top = "\n".join((ROOT / "README.md").read_text().splitlines()[:16])
    assert "pipx install ." in top and "slipstream" in top


def test_no_network_code() -> None:
    """Nothing in the app may import a networking library."""
    banned = {
        "socket",
        "ssl",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
    }
    for file in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not banned & {n.split(".")[0] for n in names}, file


def test_lab_modules_load_without_the_screens() -> None:
    """The solver must be usable from a script without pulling in the UI."""
    import subprocess

    code = "import slipstream.aero.runner, sys; print('textual' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert re.fullmatch(r"False\s*", out.stdout)
