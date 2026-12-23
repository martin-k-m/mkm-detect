"""The numbers in the repository must come from the committed results."""

import json
import pathlib
import re

from qa.report import METHODS, markdown

ROOT = pathlib.Path(__file__).resolve().parent.parent


def results():
    return json.loads((ROOT / "results/results.json").read_text())


def test_results_md_is_made_from_results_json():
    assert markdown(results()) == (ROOT / "results/results.md").read_text()
    assert set(results()["methods"]) == set(METHODS)


def test_every_number_row_in_the_readme_is_in_results_md():
    table = set((ROOT / "results/results.md").read_text().splitlines())
    rows = [line for line in (ROOT / "README.md").read_text().splitlines()
            if line.startswith("| ") and re.search(r"\d\.\d", line) and "(was)" not in line]
    assert rows and not [r for r in rows if r not in table]
