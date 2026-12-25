"""Every command that the public site gives a visitor must be one that the programs accept."""
from pathlib import Path
import re
import shlex

import pytest

from paper2bench import cli
from paper2bench.executor_factory import build_executor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SOURCES = ["data.js", "release-data.js", *sorted(path.name for path in DOCS.glob("*.jsx"))]


def _commands():
    """(file, command) for every quoted string in the site's sources that starts one of the programs."""
    found = []
    for name in SOURCES:
        text = (DOCS / name).read_text(encoding="utf-8")
        for quote in "'\"":
            for line in re.findall(rf"{quote}((?:(?:cd|docker pull) [\w.:-]+ && )?(?:paper2bench(?:-repro)?|python) [^{quote}\n]+){quote}", text):
                found += [(name, part) for part in line.split(" && ") if part.startswith(("paper2bench", "python"))]
    return sorted(set(found))


COMMANDS = _commands()


def test_the_image_is_fetched_before_the_first_check():
    # The program never downloads an image, so without this the check fails on a new machine.
    page = (DOCS / "site-app.jsx").read_text(encoding="utf-8")
    hero = page[page.index("function Hero()"):page.index("function WalkthroughSection()")]
    assert f'cmd="docker pull {build_executor().image} && paper2bench doctor --execution"' in hero


def test_the_commands_are_found():
    words = {command.split()[1] for _, command in COMMANDS if command.startswith("paper2bench ")}
    assert {"run", "download", "extract", "plan", "execute", "doctor", "check-draft", "validate", "status"} <= words
    assert len(COMMANDS) >= 18


@pytest.mark.parametrize("name, command", [pair for pair in COMMANDS if pair[1].startswith("paper2bench ")])
def test_the_program_accepts_the_command(name, command):
    arguments = cli.build_parser().parse_args(shlex.split(command)[1:])
    assert arguments.command == command.split()[1]


@pytest.mark.parametrize("name, command", [pair for pair in COMMANDS if pair[1].startswith("paper2bench-repro ")])
def test_the_optional_program_accepts_the_command(name, command):
    pytest.importorskip("pydantic")
    pytest.importorskip("httpx")
    from paper2bench.repro._cli import parser
    parser().parse_args(shlex.split(command)[1:])


@pytest.mark.parametrize("name, command", COMMANDS)
def test_the_files_it_names_are_in_the_repository(name, command):
    for word in shlex.split(command):
        if re.match(r"(examples|scripts)/", word):
            assert (ROOT / word).exists(), word
