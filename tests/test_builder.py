"""The model builder: the deck as a lossless document, records and tables, designs and the
decks generated from them, the project file, and the deck variants of an inversion.

OPM Flow's own reading of a deck is the reference throughout: the scanner must find the
keywords OPM's parser finds, in the same order, and every generated or edited deck must
initialise in Flow without an error. Norne is used when the research repository's copy is
present (``GNN_NORNE`` names another)."""

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from builder import design as B
from builder import records as R
from builder import variants
from builder.deck import Deck, DeckError, to_zip
from builder.project import Project, read_record_csv, read_records, record_of, write_record_csv

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "templates"
NORNE = Path(os.environ.get("GNN_NORNE", ROOT.parent / "Delta-PINNs" / "data" / "norne"))


def _tree(root: Path, deck: str) -> dict[str, bytes]:
    tree = {deck: (root / deck).read_bytes()}
    inc = root / "INCLUDE"
    if inc.is_dir():
        tree.update({str(p.relative_to(root)): p.read_bytes() for p in inc.rglob("*") if p.is_file()})
    return tree


def _opm_keywords(path: Path) -> list[str]:
    import opm.io
    from opm.io.parser import ParseContext, Parser

    context = ParseContext([("PARSE_*", opm.io.action.ignore), ("*", opm.io.action.ignore)])
    return [kw.name for kw in Parser().parse(str(path), context) if kw.name not in ("INCLUDE", "END")]


DECKS = [("SPE1", TEMPLATES, "SPE1CASE1.DATA"), ("SPE-2", TEMPLATES, "SPE-2-cartesian-equi.DATA"),
         ("Norne", NORNE, "NORNE_ATW2013.DATA")]


@pytest.mark.parametrize("label,root,name", DECKS, ids=[d[0] for d in DECKS])
def test_the_scanner_reads_the_keywords_opm_reads_and_writes_every_byte_back(label, root, name):
    if not (root / name).is_file():
        pytest.skip(f"no {label} deck at {root}")
    tree = _tree(root, name)
    deck = Deck.from_tree(tree, name)
    assert deck.missing == []
    mine = [k.name for _, k in deck.walk() if k.name not in ("INCLUDE", "END")]
    assert mine == _opm_keywords(root / name)
    assert deck.tree() == tree
    assert not deck.changed()


def test_an_edit_rewrites_its_own_file_and_leaves_every_other_byte_alone(tmp_path):
    if not (NORNE / "NORNE_ATW2013.DATA").is_file():
        pytest.skip("no Norne deck")
    tree = _tree(NORNE, "NORNE_ATW2013.DATA")
    deck = Deck.from_tree(tree, "NORNE_ATW2013.DATA")
    equil = deck.first("EQUIL")
    owner = deck.file_of(equil).path
    rows = [r for r in R.parse_records(equil.data()) if r]
    rows[0][2] = float(rows[0][2]) + 5.0
    equil.set_body(R.format_records(rows, terminate=False))
    out = deck.tree()
    assert [p for p in tree if out[p] != tree[p]] == [owner]
    again = Deck.from_tree(out, "NORNE_ATW2013.DATA")
    assert float(R.parse_records(again.first("EQUIL").data())[0][2]) == rows[0][2]


def test_keywords_are_added_where_their_section_ends_and_removed_cleanly():
    deck = Deck.from_tree({"S.DATA": (TEMPLATES / "SPE1CASE1.DATA").read_bytes()}, "S.DATA")
    added = deck.append("GRID", "MULTIPLY", " 'PERMZ' 0.5 /\n/")
    order = [k.name for k in deck.root.keywords]
    assert order.index("MULTIPLY") < order.index("PROPS") and order.index("MULTIPLY") > order.index("GRID")
    assert added.section == "GRID" and deck.changed()
    deck.put("SOLUTION", "EQUIL", " 8400 4800 8460 0 8300 0 1 0 0 /")
    assert R.parse_records(deck.first("EQUIL").data())[0][2] == "8460"
    deck.remove(added)
    assert not deck.has("MULTIPLY")
    deck.ensure_section("EDIT")
    order = [k.name for k in deck.root.keywords]
    assert order.index("GRID") < order.index("EDIT") < order.index("PROPS")
    with pytest.raises(DeckError):
        Deck.from_tree({"A.DATA": b"RUNSPEC\n"}, "B.DATA")


def test_a_bare_word_inside_a_record_is_data_and_a_title_is_its_own_line():
    deck = Deck.from_text("RUNSPEC\nTITLE\nPRESSURE TEST\nRPTSOL\n PRESSURE\n SWAT /\nDIMENS\n 1 1 1 /\n")
    assert [k.name for _, k in deck.walk()] == ["RUNSPEC", "TITLE", "RPTSOL", "DIMENS"]
    assert deck.first("RPTSOL").data() == " PRESSURE\n SWAT /"


def test_records_tables_and_arrays_read_and_write():
    assert R.parse_records(" 'B-2H' 'G' 3*  1.5 / comment\n 'a b'  2*'x y' /\n/") == [
        ["B-2H", "G", None, None, None, "1.5"], ["a b", "x y", "x y"], []]
    assert R.parse_array("PORO\n 3*0.2 0.25 -- c\n 2*0.3 /".split("\n", 1)[1]).tolist() == [0.2, 0.2, 0.2, 0.25, 0.3, 0.3]
    arr = np.array([500.0] * 100 + [50.0] * 100 + [200.0] * 100)
    assert R.format_array(arr).strip() == "100*500 100*50 100*200 /"
    tables = [np.array([[0.2, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]]), np.array([[0.1, 0.0, 0.9, 1.5]])]
    back = R.parse_tables(R.format_tables(tables), 4)
    assert all(np.allclose(a, b) for a, b in zip(tables, back))
    deck = Deck.from_tree({"S.DATA": (TEMPLATES / "SPE1CASE1.DATA").read_bytes()}, "S.DATA")
    pvto = R.parse_pvto(deck.first("PVTO").data())
    again = R.parse_pvto(R.format_pvto(pvto))
    assert all(np.allclose(a, b) for t1, t2 in zip(pvto, again) for a, b in zip(t1, t2))
    rows = R.parse_records(deck.first("COMPDAT").data())
    assert R.parse_records(R.format_records([r for r in rows if r])) == rows
    assert [R.fmt(v) for v in (1.0, 0.25, 3, "PROD", None, 8325.5)] == ["1", "0.25", "3", "'PROD'", "1*", "8325.5"]


# ------------------------------------------------------------------------- designs
def _check(tree: dict[str, bytes], deck: str, tmp_path: Path) -> dict:
    from modules import frames
    from modules.flows import check

    bundle = to_zip(tree)
    items = list(check.run(bundle, deck, work_root=tmp_path))
    metrics = [frames.parse(i)[3] for i in items if i[0] == "metrics"][0]
    metrics["diags"] = [frames.parse(i)[3] for i in items if i[0] == "diag"]
    return metrics


def test_the_templates_initialise_in_flow_without_an_error(tmp_path):
    from ui.session import TEMPLATES as MADE

    for name, make in MADE.items():
        project = make()
        tree, deck = project.tree()
        found = _check(tree, deck, tmp_path)
        assert found["errors"] == 0, (name, found["diags"])
        if project.design is not None:
            assert found["warnings"] == 0, (name, found["diags"])
            g = project.design["grid"]
            assert found["active_cells"] == int(B.actnum(project.design).sum())
            assert (found["nx"], found["ny"], found["nz"]) == (g["nx"], g["ny"], g["nz"])
            assert found["wells"] == len(project.design["wells"])


def test_a_faulted_metric_design_with_a_horizontal_well(tmp_path):
    d = B.default_design("FAULTED", "METRIC")
    d["grid"]["faults"] = [{"name": "F1", "nodes": [[7, 0], [7, 5], [9, 9], [9, 15]], "throw": 15.0,
                            "downthrown": "right", "mult": 0.1}]
    d["grid"]["inactive"] = [{"i": [1, 2], "j": [14, 15], "k": [1, 5]}, {"cells": [[15, 1], [15, 2]], "k": [1, 2]}]
    d["wells"].append({"name": "HZ1", "kind": "producer", "phase": "OIL", "trajectory": [[3, 3, 1], [3, 3, 2], [9, 4, 2.4]],
                       "diameter": 0.15, "skin": 1.0})
    d["schedule"]["events"] += [{"date": "2026-06-01", "well": "HZ1", "control": "BHP", "rate": 120.0},
                                {"date": "2029-01-01", "well": "HZ1", "control": "SHUT"}]
    gen = B.generate(d)
    found = _check(gen.tree, gen.deck_name, tmp_path)
    assert found["errors"] == 0 and found["warnings"] == 0, found["diags"]
    assert found["active_cells"] == 1125 - 20 - 4 and found["units"] == "METRIC"
    conns = B.completions(B.normalized(d), d["wells"][2])
    assert conns[0][:3] == (3, 3, 1) and conns[-1][:3] == (9, 4, 2) and {c[3] for c in conns} == {"Z", "X"}
    shift, faces = B.fault_offsets(B.normalized(d)["grid"])
    assert len(faces) == 17 and set(np.unique(shift)) == {0.0, 15.0}   # 5 + 6 + 6 cell edges
    text = gen.tree["FAULTED.DATA"].decode()
    assert "FAULTS" in text and "MULTFLT" in text and "METRIC" in text


def test_a_trace_is_walked_along_the_cell_edges_nearest_it():
    assert B.staircase([(7, 0), (7, 3), (9, 5)]) == [(7, 0), (7, 1), (7, 2), (7, 3), (8, 3), (8, 4), (9, 4), (9, 5)]


def test_property_recipes(tmp_path):
    d = B.default_design()
    d["properties"]["PORO"] = [{"op": "constant", "value": 0.2},
                               {"op": "box", "value": 0.3, "i": [1, 2], "j": [1, 1], "k": [1, 1]},
                               {"op": "cells", "value": 2.0, "mode": "multiply", "cells": [[15, 15]], "k": [5, 5]}]
    d["regions"]["FIPNUM"] = [{"op": "constant", "value": 1}, {"op": "box", "value": 2, "i": [8, 15]}]
    d["properties"]["NTG"] = [{"op": "constant", "value": 1.0}, {"op": "region", "array": "FIPNUM", "id": 2, "value": 0.8}]
    arrays = B.evaluate_all(d)
    poro = arrays["PORO"]
    assert poro[0, 0, 0] == poro[0, 0, 1] == 0.3 and poro[0, 0, 2] == 0.2 and poro[4, 14, 14] == 0.4
    assert set(np.unique(arrays["FIPNUM"])) == {1, 2} and arrays["NTG"][0, 0, 14] == 0.8 and arrays["NTG"][0, 0, 0] == 1.0
    assert np.allclose(arrays["PERMZ"], 0.1 * arrays["PERMX"])
    assert np.allclose(arrays["PERMX"], 10 ** (-1.0 + 14.0 * poro))


@pytest.mark.parametrize("change,message", [
    (lambda d: d["regions"]["SATNUM"].append({"op": "constant", "value": 2}), "SATNUM reaches 2"),
    (lambda d: d["grid"]["faults"].append({"name": "F", "nodes": [[0, 0], [99, 0]]}), "outside the grid"),
    (lambda d: d["wells"][0].update(trajectory=[[1, 1, 1]]) or d["grid"].update(inactive=[{"i": [1, 1], "j": [1, 1]}]),
     "no active cell"),
    (lambda d: d["schedule"]["events"].append({"date": "2026-01-01", "well": "NOBODY", "control": "ORAT", "rate": 1}),
     "'NOBODY'"),
    (lambda d: d["schedule"].update(end="2024-01-01"), "end after the start"),
    (lambda d: d.update(phases=["OIL", "WATER", "DISGAS"]), "dissolved gas needs"),
])
def test_a_design_that_cannot_become_a_deck_says_why(change, message):
    d = B.default_design()
    change(d)
    problems = B.check(d)
    assert problems and message in problems[0]


# ------------------------------------------------------------------------- project and variants
def test_a_project_file_holds_the_model_the_boundary_the_record_and_the_prior():
    p = Project.designed(B.default_design("ROUND"))
    p.record = [{"well": "PROD1", "days": 31.0, "WBHP": 3000.0, "WOPR": 2000.0, "WWPR": None, "WGPR": 1.5,
                 "WWIR": None, "WGIR": None}]
    p.prior["woc"] = 33.0
    data, deck = p.bundle()
    back = Project.load(data, "ROUND.gnn")
    assert back.kind == "designed" and back.design == p.design and back.record == p.record
    assert back.prior["woc"] == 33.0 and back.history_end_days() == p.history_end_days() == 1095.0
    assert back.tree()[0] == p.tree()[0] and deck == "ROUND.DATA"
    p.detach()
    assert p.kind == "imported" and p.history_end_days() == 1095.0
    again = Project.load(p.bundle()[0], "ROUND.gnn")
    assert again.kind == "imported" and again.tree()[0] == p.tree()[0]
    assert again.design_reference == back.design
    one = Project.load((TEMPLATES / "SPE1CASE1.DATA").read_bytes(), "spe1.data")
    assert one.kind == "imported" and one.deck.root.path == "spe1.data"
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as z:
        z.writestr("model/SPE1CASE1.DATA", (TEMPLATES / "SPE1CASE1.DATA").read_bytes())
    assert Project.load(nested.getvalue(), "model.zip").deck.root.path == "SPE1CASE1.DATA"


def test_a_record_reads_from_csv_and_writes_back():
    text = b"Well,Days,WBHP,WOPR\nP1,31,3000,2000\nP1,59,2950,\n"
    rows = read_record_csv(text)
    assert rows[1] == {"well": "P1", "days": 59.0, "WBHP": 2950.0, "WOPR": None, "WWPR": None, "WGPR": None,
                       "WWIR": None, "WGIR": None}
    assert read_record_csv(write_record_csv(rows)) == rows
    with pytest.raises(ValueError, match="'well' and a 'days'"):
        read_record_csv(b"name,t\nP1,3\n")


def test_a_project_is_saved_as_json_and_opened_again():
    p = Project.designed(B.default_design("ROUND"))
    p.record = [{"well": "PROD1", "days": 31.0, "WBHP": 3000.0, "WOPR": 2000.0, "WWPR": None, "WGPR": 1.5,
                 "WWIR": None, "WGIR": None}]
    p.prior["woc"] = 33.0
    document = json.loads(json.dumps(p.to_document()))
    assert "files" not in document                       # the deck is generated from the design
    back = Project.from_document(document)
    assert back.kind == "designed" and back.design == p.design and back.record == p.record
    assert back.prior == p.prior and back.history_end_days() == p.history_end_days()
    assert back.bundle() == p.bundle()                   # a job receives the same bytes
    # An imported deck keeps every byte, those of a file that is no text included.
    p.detach()
    tree, deck_name = p.tree()
    tree = {**tree, "include/latin.inc": "-- Åsgard\nPORO\n 300*0.3 /\n".encode("latin-1"), "grid.bin": bytes(range(256))}
    imported = Project.imported(tree, deck_name)
    imported.settings["history_end_days"] = 90.0
    document = json.loads(json.dumps(imported.to_document()))
    assert isinstance(document["files"][deck_name], str) and "base64" in document["files"]["grid.bin"]
    again = Project.from_document(document)
    assert again.kind == "imported" and again.tree() == (tree, deck_name) and again.history_end_days() == 90.0


@pytest.mark.parametrize(("change", "message"), [
    (lambda d: d.update(format="other"), "it is no reservoir model that gNN reads"),
    (lambda d: d.update(version=2), "version 2 of the project format"),
    (lambda d: d.update(project=[]), "no JSON objects"),
    (lambda d: d["files"].update({"../x.inc": "PORO"}), "does not stay inside"),
    (lambda d: d["files"].update({"/etc/x.inc": "PORO"}), "does not stay inside"),
    (lambda d: d["files"].update({"x.inc": 3}), "neither text nor base64"),
    (lambda d: d["files"].clear(), "no file 'SPE1CASE1.DATA'"),
    (lambda d: d.update(record=[{"well": "P1"}]), "record 1 needs"),
    (lambda d: d.update(prior={"woc": "wide"}), "prior"),
])
def test_a_document_that_is_no_project_says_why(change, message):
    name = "SPE1CASE1.DATA"
    document = Project.imported({name: (TEMPLATES / name).read_bytes()}, name).to_document()
    change(document)
    with pytest.raises(ValueError, match=message):
        Project.from_document(document)


def test_a_record_reads_from_json_records():
    rows = read_records([{"Well": "P1", "days": 31, "wbhp": 3000}, {"well": "P1", "Days": 59.5, "WOPR": None}])
    assert rows == read_record_csv(b"well,days,WBHP,WOPR\nP1,31,3000,\nP1,59.5,,\n")
    for bad, message in (({"well": []}, "no list"), ([{"well": "P1", "days": "31"}], "record 1 needs"),
                         ([{"days": 3}], "record 1 needs"), ([5], "record 1 needs"),
                         ([{"well": "P1", "days": 1, "WBHP": "high"}], "'high' for WBHP")):
        with pytest.raises(ValueError, match=message):
            read_records(bad)


def test_a_record_is_made_of_production_data():
    rows = [{"well": "P1", "date": "2015-02-01", "oil_rate": 2000.0, "bhp": 3000}, {"well": "P1", "days": 59.0}]
    record = record_of(rows, "2015-01-01")
    assert record[0] == {"well": "P1", "days": 31.0, "WBHP": 3000.0, "WOPR": 2000.0, "WWPR": None, "WGPR": None,
                         "WWIR": None, "WGIR": None}
    assert record[1]["days"] == 59.0
    for start, message in ((None, "start date is not known"), ("2015-03-01", "record 1 lies before the start")):
        with pytest.raises(ValueError, match=message):
            record_of(rows, start)
    # The deck says its units and its first day.
    name = "SPE1CASE1.DATA"
    spe1 = Project.imported({name: (TEMPLATES / name).read_bytes()}, name)
    assert (spe1.units(), spe1.start()) == ("FIELD", "2015-01-01")
    metric = Project.designed({**B.default_design("M"), "units": "METRIC", "start": "2020-05-04"})
    assert (metric.units(), metric.start()) == ("METRIC", "2020-05-04")
    metric.detach()
    assert (metric.units(), metric.start()) == ("METRIC", "2020-05-04")


def test_decks_and_records_are_converted_on_the_users_machine(tmp_path):
    import subprocess

    def convert(source):
        subprocess.run([sys.executable, ROOT / "tools" / "to_json.py", source], check=True, capture_output=True)
        return json.loads(source.with_suffix(".json").read_text())

    folder = tmp_path / "model"
    (folder / "include").mkdir(parents=True)
    text = (TEMPLATES / "SPE1CASE1.DATA").read_text()
    assert "\nPORO\n" in text
    head, tail = text.split("\nPORO\n", 1)
    body, rest = tail.split("/", 1)
    (folder / "include" / "poro.inc").write_text(f"PORO\n{body}/\n")
    (folder / "MODEL.DATA").write_text(f"{head}\nINCLUDE\n 'include/poro.inc' /\n{rest}")
    (folder / "secret.txt").write_text("not part of the deck")
    project = Project.from_document(convert(folder / "MODEL.DATA"))
    assert sorted(project.tree()[0]) == ["MODEL.DATA", "include/poro.inc"] and not project.deck.missing

    old = tmp_path / "OLD.gnn"
    old.write_bytes(project.bundle()[0])
    assert Project.from_document(convert(old)).tree() == project.tree()

    record = tmp_path / "record.csv"
    record.write_text("well,days,WBHP\nP1,31,3000\n")
    assert read_records(convert(record)) == read_record_csv(record.read_bytes())


def test_variants_edit_the_vertical_permeability_and_the_contacts_and_nothing_else():
    p = Project.designed(B.default_design("VAR"))
    tree, deck_name = p.tree()
    deck = Deck.from_tree(tree, deck_name)
    assert variants.properties_of(deck, 8010.0, 8240.0) == ["kvkh", "woc"]   # the GOC lies above the top
    assert variants.properties_of(deck, 7900.0, 8240.0) == ["kvkh", "woc", "goc"]
    values = variants.physical([1.0, -0.5], ["kvkh", "woc"], {"kvkh": 0.7, "woc": 20.0}, {"woc": 8110.0})
    assert values["kvkh"] == pytest.approx(np.exp(0.7)) and values["woc"] == pytest.approx(8100.0)
    out = variants.variant(tree, deck_name, values)
    changed = [path for path in tree if out[path] != tree[path]]
    assert changed == [deck_name]
    edited = Deck.from_tree(out, deck_name)
    assert R.parse_records(edited.first("MULTIPLY").data())[0] == ["PERMZ", "2.0137527"]
    assert edited.first("MULTIPLY").section == "GRID"
    assert float(R.parse_records(edited.first("EQUIL").data())[0][2]) == pytest.approx(8100.0)
    u = variants.latin_hypercube(8, 2, np.random.default_rng(0))
    for j in range(2):          # one sample per stratum of every dimension
        from scipy.stats import norm

        assert sorted(np.floor(norm.cdf(u[:, j]) * 8).astype(int).tolist()) == list(range(8))


def test_the_page_renders_and_its_buttons_call_the_five_operations():
    from perdlit._script import check_page

    summary = check_page("page", "workflow")
    assert [b["label"] for b in summary["buttons"]] == ["Check", "Simulate", "History match", "Match + forecast", "Invert"]
    assert summary["registered_ops"] == ["check", "history_forecast", "history_match", "invert", "simulate"]
    assert {"tabs", "tree", "data_editor", "map2d", "menu", "action"} <= set(summary["widgets"])


class Page:
    """The page of one session, to which files are given as in a local preview."""

    def __init__(self):
        from perdlit._context import Session
        from perdlit._script import ScriptRunner

        self.runner, self.session = ScriptRunner("page"), Session(id="s")

    def draw(self) -> list[dict]:
        from perdlit._elements import REGIONS
        from perdlit._runs import RunTable

        def flat(node):
            yield node
            for child in node.get("children") or []:
                yield from flat(child)

        tree = self.runner.run(self.session, RunTable()).tree()
        nodes = [node for region in REGIONS for node in flat(tree[region])]
        assert not [node["body"] for node in nodes if node["type"] == "error"]
        return nodes

    def choose(self, label: str, name: str, content) -> list[dict]:
        from perdlit._context import UploadedFile

        button = next(node for node in self.draw() if node["type"] == "get_data" and node["label"] == label)
        self.session.uploads[button["id"]] = UploadedFile(
            name=name, type="application/json", data=json.dumps(content).encode())
        return self.draw()


    def press(self, label: str) -> list[dict]:
        from perdlit._runs import RunTable

        button = next(node for node in self.draw() if node.get("label") == label)
        self.runner.run(self.session, RunTable(), clicked=button["id"])
        return self.draw()


def _says(nodes, text) -> bool:
    return any(text in str(node.get("body")) for node in nodes)


def test_the_page_saves_opens_and_imports_projects_and_records(tmp_path, monkeypatch):
    monkeypatch.setenv("PERD_LOCAL_FILES", str(tmp_path))
    page = Page()
    name = "SPE1CASE1.DATA"
    deck = Project.imported({name: (TEMPLATES / name).read_bytes()}, name)
    assert _says(page.choose("Import a deck", "field.json", deck.to_document()), "Opened field.json")
    assert page.session.state["project"].tree() == deck.tree()

    # A file that cannot be opened says so, and the open project stays.
    nodes = page.choose("Import a deck", "rates.json", [{"well": "PROD", "days": 1}])
    assert _says(nodes, "rates.json could not be opened:** it is no reservoir model")
    assert _says(page.draw(), "rates.json could not be opened") and page.session.state["project"].kind == "imported"

    # The record survives the next runs, and an edit of it is not overwritten by the file.
    production = [{"well": "PROD", "date": "2015-02-01", "bhp": 3000}]
    nodes = page.choose("Import a record", "record.json", production)
    assert _says(nodes, "Imported 1 record rows from record.json")
    project = page.session.state["project"]
    assert project.record[0]["WBHP"] == 3000.0
    page.press("Save")
    project.record = []
    page.draw()
    assert project.record == []
    early = [{"well": "PROD", "date": "2014-12-31", "bhp": 3000}]
    assert _says(page.choose("Import a record", "bad.json", early), "bad.json could not be read")

    # What Save wrote opens in another session, the record included.
    saved = json.loads((tmp_path / "SPE1CASE1.json").read_text())
    other = Page()
    assert _says(other.choose("Open a project", "SPE1CASE1.json", saved), "Opened SPE1CASE1.json")
    back = other.session.state["project"]
    assert back.tree() == deck.tree() and back.record[0]["WBHP"] == 3000.0
    assert _says(other.choose("Open a project", "x.json", {"a": 1}), "holds no state")
