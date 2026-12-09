"""Export the aphantasia thesis tasks (scripts + READMEs) for the Thesis page.

Usage (from the repo root):
    python3 tools/export_thesis_tasks.py [path/to/AphantasiaThesisTasks]

The default source folder is ~/AphantasiaThesisTasks. For each task this writes:
    docs/assets/thesis/<slug>/<file>     downloadable copies of the scripts and README
    docs/assets/data/thesis-<slug>.js    README (markdown) + one code cell per script

Only scripts and READMEs are exported: no participant data, spreadsheets,
stimulus files, vendor packages or backups.
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

TASKS = [
    # slug, folder, files in display order (the README first, if there is one)
    ("brp", "Binocular-Rivalry Task", ["README.md", "BRP_Aphantasia.py", "run_experiment.sh"]),
    ("plr", "plr_task", ["README.md", "plr_task.py", "plr_config.py", "plr_stimuli.py", "plr_lut.py",
                         "luminance_calibration.py", "analyze_plr.py"]),
    ("scl", "SCL Task", ["scl_story_task.py", "biopac_trigger_test.py"]),
    ("eeg", "EEG Task", ["README.md", "imagery_probe_task.py", "netstation_marker_test.py"]),
]

# README sections (## headings) left out of the published copies.
OMIT_SECTIONS = {
    ("plr", "README.md"): ["Pre-registration issues to fix before registering"],
}


def omit_sections(text, headings):
    """Drop each '## heading' section, up to the next heading of level 1 or 2."""
    out, skipping = [], False
    for line in text.splitlines(keepends=True):
        if line.startswith("## ") or line.startswith("# "):
            skipping = line.lstrip("#").strip() in headings
        if not skipping:
            out.append(line)
    return "".join(out)


def main():
    src_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "AphantasiaThesisTasks"
    for slug, folder, files in TASKS:
        out_dir = DOCS / "assets" / "thesis" / slug
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        cells, downloads = [], []
        for name in files:
            src = src_root / folder / name
            text = src.read_text(encoding="utf-8")
            if not text.strip():
                continue  # skip empty files
            omit = OMIT_SECTIONS.get((slug, name))
            if omit:
                text = omit_sections(text, omit)
                (out_dir / name).write_text(text, encoding="utf-8")
            else:
                shutil.copy2(src, out_dir / name)
            href = f"assets/thesis/{slug}/{name}"
            downloads.append({"name": name, "href": href})
            if name.lower().endswith(".md"):
                cells.append({"type": "markdown", "source": text})
            else:
                lang = "bash" if name.endswith(".sh") else "python"
                cells.append({"type": "code", "name": name, "lang": lang, "download": href,
                              "source": text.rstrip("\n"), "outputs": []})
        payload = {"name": folder, "kind": "files", "downloads": downloads, "cells": cells}
        out_file = DOCS / "assets" / "data" / f"thesis-{slug}.js"
        out_file.write_text(
            "window.NOTEBOOKS = window.NOTEBOOKS || {};\n"
            f"window.NOTEBOOKS[{json.dumps('thesis-' + slug)}] = {json.dumps(payload, indent=1)};\n",
            encoding="utf-8",
        )
        print(f"{folder}: {len(downloads)} files -> {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
