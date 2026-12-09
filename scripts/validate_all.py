"""Check file integrity, Markdown links, the publication gallery and configuration."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parents[1]

def main():
    manifest=json.loads((ROOT/"data/manifest.json").read_text())
    tracked={x.relative_to(ROOT).as_posix() for folder in ("benchmarks","reference_results") for x in (ROOT/"data"/folder).rglob("*") if x.is_file()}
    assert {x["path"] for x in manifest["files"]}==tracked, "manifest coverage"
    for record in manifest["files"]:
        p=ROOT/record["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record["sha256"],p
        assert all((ROOT/g).is_file() for g in record["generators"]),p
    broken=[]
    docs=[*ROOT.glob("*.md"),*(ROOT/"docs").rglob("*.md"),ROOT/"data/README.md"]
    docs.append(ROOT/"reports/reference/README.md")
    for path in docs:
        for target in re.findall(r"\]\(([^)\s]+)\)",path.read_text()):
            if target.startswith(("https://","http://","#","mailto:")): continue
            p=path.parent/unquote(target.split("#")[0].strip("<>"))
            if not p.exists(): broken.append((path.name,target))
    assert not broken,broken
    reports = [
        "reports/phase1/SIDM_initial_capture.pdf",
        "reports/phase2/SIDM_collisional_evolution.pdf",
        "reports/phase3/SIDM_long_term_evolution.pdf",
        "reports/supplementary/SIDM_supplementary_notes.pdf",
    ]
    for name in reports:
        assert (ROOT/name).read_bytes().startswith(b"%PDF-"), name
    manuscript = (ROOT/reports[0]).read_bytes()
    assert hashlib.sha256(manuscript).hexdigest() == "82ba8ce263afe26dc3a6e1ab5eea1234c89c3c9ed99ad8cf7ed276f1b49806b7"
    for lang in ("README.md","README_zh.md"):
        content=(ROOT/lang).read_text()
        for name in [*reports, "reports/reference/README.md"]:
            assert f"]({name})" in content, (lang,name)
        assert "![" in content, lang
    assert len(json.loads((ROOT/"configs/runs.json").read_text())["runs"])==22
    print(f"{len(tracked)} data checksums, {len(docs)} documents, two galleries, 22 run configurations verified")
if __name__=="__main__":
    main()
