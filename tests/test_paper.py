"""The paper, the landing page and its demo speak of the same model with the same numbers: paper/make_numbers.py writes them all."""
import pytest
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "paper").is_dir():
    pytest.skip("the paper is not in the public repository", allow_module_level=True)
read = lambda f: (ROOT / f).read_text(encoding="utf-8")  # noqa: E731
OURS = re.search(r'(?m)^OURS = "([^"]+)"', read("paper/make_numbers.py"))[1]
SITE = json.loads(read("site/results.json"))
VALUES = dict(re.findall(r"\\expandafter\\def\\csname val@([^\\]+)\\endcsname\{(.*)\}\n", read("paper/numbers.tex")))
PAGES = ("site/index.html", "site/en.html")


def test_one_model_everywhere():
    assert SITE["name"] == OURS
    assert re.search(r'(?m)^export const MODEL = "([^"]+)"', read("site/dictation.mjs"))[1] == OURS
    assert f"Model: `{OURS}`" in read("paper/numbers.md")


def test_site_numbers_are_the_papers():
    ours = next(r for r in SITE["rows"] if r["ours"])
    assert ours["mb"] == int(VALUES["ours.mb"])
    for test in SITE["tests"]:
        assert f"{ours[test['id']]:.1f}" == VALUES[f"ours.{test['id']}"]
    for row, mode in zip(SITE["medicines"], ("safe", "plain")):
        assert [str(row[k]) for k in ("names", "noisy", "doses")] == [VALUES[f"ours.{x}"] for x in (f"recordings.{mode}.names", f"noisy.{mode}.names", f"recordings.{mode}.doses")]


def test_every_number_of_the_pages_exists_and_both_languages_have_the_same():
    used = [re.findall(r'data-val="([^"]+)"', read(p)) for p in PAGES]
    assert used[0] == used[1] and used[0]
    for path in used[0]:
        at = SITE
        for k in path.split("."):
            at = at[int(k)] if isinstance(at, list) else at[k]
        assert isinstance(at, int | float), path


def test_every_number_of_the_paper_exists():
    text = re.sub(r"(?<!\\)%.*", "", read("paper/main.tex"))
    assert not set(re.findall(r"\\val\{([^}]*)\}", text)) - VALUES.keys()


def test_no_claim_of_being_the_best_of_its_size():
    for f in ("paper/main.tex", *PAGES):
        assert not re.search(r"(best|melhor)[^.<]{0,60}50(~|\\,| |&nbsp;)?MB", read(f), re.I), f
