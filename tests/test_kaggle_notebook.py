import pytest

import build_kaggle_notebook


@pytest.mark.parametrize("name", build_kaggle_notebook.CONTENTS)
def test_notebook_matches_package_source(name):
    committed = (build_kaggle_notebook.NOTEBOOKS / name).read_text(encoding="utf-8")
    assert committed == build_kaggle_notebook.build(name), "run scripts/build_kaggle_notebook.py"
