"""Turn a reservoir model or a well record into the JSON that the gNN app imports.

    python tools/to_json.py MODEL.gnn                  a project saved before the JSON form
    python tools/to_json.py model/MODEL.DATA           a deck, with the files it includes
    python tools/to_json.py model.zip                  a zipped deck tree
    python tools/to_json.py record.csv                 a well record (well, days, WBHP, WOPR, ...)
    python tools/to_json.py RUN.SMSPEC (or RUN.ESMRY)  a well record from an Eclipse summary

The result is written next to the source, or to ``-o OUT``. PERD's file manager takes JSON
alone, so decks and records are converted on the user's machine. The summaries need
``opm-simulators``, and everything else needs NumPy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from builder.deck import Deck  # noqa: E402
from builder.project import Project, read_record_csv, read_record_summary  # noqa: E402


def deck_tree(path: Path) -> dict[str, bytes]:
    """The deck and the files it includes, which are read from its folder and below."""
    folder = path.parent.resolve()
    tree = {path.name: path.read_bytes()}
    while True:
        found = {}
        for missing in Deck.from_tree(tree, path.name).missing:
            target = (folder / PurePosixPath(missing.replace("\\", "/"))).resolve()
            if target.is_file() and target.is_relative_to(folder):
                name = target.relative_to(folder).as_posix()
                if name not in tree:
                    found[name] = target.read_bytes()
        if not found:
            return tree
        tree.update(found)


def convert(path: Path) -> tuple[object, str]:
    """``(JSON document, one line on it)``."""
    kind = path.suffix.lower()
    if kind == ".csv":
        rows = read_record_csv(path.read_bytes())
        return rows, f"{len(rows)} record rows"
    if kind in (".smspec", ".esmry"):
        beside = [p for p in path.parent.iterdir() if p.stem == path.stem]
        files = [p for p in beside if p == path or (kind == ".smspec" and p.suffix.lower() == ".unsmry")]
        rows = read_record_summary({p.name: p.read_bytes() for p in files})
        return rows, f"{len(rows)} record rows"
    if kind == ".data":
        project = Project.imported(deck_tree(path), path.name)
    else:
        project = Project.load(path.read_bytes(), path.name)
    line = f"{project.kind} model {project.name}"
    if project.deck is not None:
        line += f", {len(project.deck.files)} deck file(s)"
        if project.deck.missing:
            line += f". Not found: {', '.join(project.deck.missing)}"
    return project.to_document(), line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--out", type=Path, help="the JSON file, SOURCE.json next to the source by default")
    args = parser.parse_args()
    out = args.out or args.source.with_suffix(".json")
    if out.exists():
        parser.error(f"{out} exists. Name another file with -o")
    try:
        document, line = convert(args.source)
    except (OSError, ValueError) as exc:
        print(f"{args.source} could not be converted: {exc}", file=sys.stderr)
        return 1
    out.write_text(json.dumps(document) + "\n")
    print(f"{out}: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
