"""Problem-cell highlighting and HTML helpers used by the Streamlit app."""

import pandas as pd

from dqi import ui

DF = pd.DataFrame({"id": ["S1", "S2", "S1"], "age": [20, 150, 20], "major": ["DS", None, "DS"]})
FINDINGS = [{"check": "unusual_values", "column": "age", "rows": [1]},
            {"check": "missing_values", "column": "major", "rows": [1]},
            {"check": "duplicates", "column": None, "rows": [0, 2]},
            {"check": "rules", "column": "age", "rows": [99]}]          # row not in the file


def test_problem_cells_marks_columns_and_whole_rows():
    cells = ui.problem_cells(FINDINGS, DF)
    assert cells[(1, "age")] == "unusual_values" and cells[(1, "major")] == "missing_values"
    assert all(cells[(r, c)] == "duplicates" for r in (0, 2) for c in DF.columns)
    assert not any(r == 99 for r, _ in cells)


def test_problem_cells_filter_by_check():
    assert set(ui.problem_cells(FINDINGS, DF, only="unusual_values")) == {(1, "age")}


def test_highlight_colours_only_flagged_cells():
    styles = ui.highlight(DF, {(1, "age"): "unusual_values"})._compute().ctx
    assert any(prop == "background-color" for prop, _ in styles[(1, 1)])
    assert (0, 0) not in styles or not styles[(0, 0)]


def test_html_helpers_escape_text_and_mark_animation():
    assert "&lt;b&gt;" in ui.verdict(False, "<b>", animate=True)
    assert 'class="anim"' in ui.stats([(3, "findings")], animate=True)
    assert 'class="anim"' not in ui.steps([{"step": 1, "name": "x", "args": {}}], [], False)
    assert ui.hero().count("<i") == 5 * 16
