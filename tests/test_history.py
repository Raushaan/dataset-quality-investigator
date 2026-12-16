"""The Streamlit app's saved-upload history (no Streamlit needed)."""

import json

import pytest

from dqi import history

CSV = b"student_id,name,age\nS1,Ann,20\nS2,Ben,21\n"


def test_save_creates_entry_and_file(tmp_path):
    e = history.save_upload("my data.csv", CSV, root=tmp_path)
    assert e["name"] == "my_data.csv" and e["rows"] == 2 and e["columns"] == 3
    assert open(e["path"], "rb").read() == CSV
    assert history.load_index(tmp_path)[0]["id"] == e["id"]


def test_same_file_twice_reuses_entry_and_moves_it_to_top(tmp_path):
    first = history.save_upload("a.csv", CSV, root=tmp_path)
    history.save_upload("b.csv", b"x,y\n1,2\n", root=tmp_path)
    again = history.save_upload("a_copy.csv", CSV, root=tmp_path)
    entries = history.load_index(tmp_path)
    assert again["id"] == first["id"] and len(entries) == 2 and entries[0]["id"] == first["id"]


def test_rules_file_is_stored_next_to_csv(tmp_path):
    e = history.save_upload("a.csv", CSV, json.dumps({"ranges": {"age": [16, 80]}}).encode(),
                            root=tmp_path)
    assert e["has_rules"]
    assert (tmp_path / e["id"] / "rules.json").exists()


@pytest.mark.parametrize("bad", [b"{not json", b"[1, 2]"])
def test_invalid_rules_are_refused(tmp_path, bad):
    e = history.save_upload("a.csv", CSV, root=tmp_path)
    with pytest.raises(ValueError):
        history.attach_rules(e["id"], bad, root=tmp_path)
    assert not history.get_entry(e["id"], tmp_path)["has_rules"]


def test_runs_are_remembered_and_delete_removes_everything(tmp_path):
    e = history.save_upload("a.csv", CSV, root=tmp_path)
    history.add_run(e["id"], {"question": "Is it clean?", "verdict": "PASS"}, root=tmp_path)
    assert history.get_entry(e["id"], tmp_path)["runs"][0]["question"] == "Is it clean?"
    history.delete_entry(e["id"], root=tmp_path)
    assert history.load_index(tmp_path) == [] and not (tmp_path / e["id"]).exists()


def test_damaged_index_means_empty_history(tmp_path):
    (tmp_path / "index.json").write_text("{broken")
    assert history.load_index(tmp_path) == []


def test_safe_name_keeps_csv_extension():
    assert history.safe_name("../../etc/passwd") == "passwd.csv"
    assert history.safe_name("Q3 sales (final).CSV") == "Q3_sales_final_.CSV"
