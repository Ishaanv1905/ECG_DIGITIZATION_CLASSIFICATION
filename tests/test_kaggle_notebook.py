import build_kaggle_notebook


def test_notebook_matches_package_source():
    committed = build_kaggle_notebook.OUTPUT.read_text(encoding="utf-8")
    assert committed == build_kaggle_notebook.build(), "run scripts/build_kaggle_notebook.py"
