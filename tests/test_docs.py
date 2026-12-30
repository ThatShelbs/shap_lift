"""The README quickstart runs, and the docs name everything that is public."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_readme_quickstart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    exec(re.search(r"```python\n(.*?)```", readme, re.S)[1], {})
    assert (tmp_path / "lift.png").exists()


def test_readme_links_work_on_pypi():
    links = re.findall(r"\]\((.*?)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert links
    for link in links:
        assert link.startswith("https://"), f"PyPI cannot follow {link}"
        path = re.search(r"shap_lift/(?:blob/|tree/)?main/(.*)", link)
        assert path is None or (ROOT / path[1]).exists(), link


def test_llms_txt_names_the_public_functions():
    text = (ROOT / "src/shap_lift/llms.txt").read_text(encoding="utf-8")
    plots = re.findall(
        r"^def ([a-z]\w*)", (ROOT / "src/shap_lift/plots.py").read_text("utf-8"), re.M
    )
    for name in {"explain", "summary", "what_if", "check", "make_pizza", *plots}:
        assert f"{name}(" in text


def test_notebook_images_exist():
    for notebook in (ROOT / "notebooks").glob("*.ipynb"):
        for image in re.findall(r"\.\./(images/\w+\.png)", notebook.read_text(encoding="utf-8")):
            assert (ROOT / image).exists(), f"{notebook.name} uses {image}"
