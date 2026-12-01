"""Intégrité de la banque de test (licences, fichiers, répartition)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "testbank"
ALLOWED = {"Public domain", "CC0", "CC BY 2.0", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 2.0", "CC BY-SA 3.0", "CC BY-SA 4.0"}


def test_sources_document_every_reference():
    src = json.loads((BANK / "SOURCES.json").read_text(encoding="utf-8"))
    files = {f.stem: f for f in (BANK / "references").rglob("*.jpg")}
    ids = {r["id"] for r in src["references"]}
    assert ids == set(files), "chaque image versionnée doit être documentée (et inversement)"
    for r in src["references"]:
        assert r["licence"] in ALLOWED, r
        assert r["source"].startswith("https://commons.wikimedia.org/"), r
        assert r["auteur"] and r["licence_url"] is not None
        assert files[r["id"]].parent.name == r["categorie"]


def test_variant_plan_is_unique_and_balanced():
    sys.path.insert(0, str(ROOT / "scripts" / "testbank"))
    import build_testbank

    refs = json.loads((BANK / "SOURCES.json").read_text(encoding="utf-8"))["references"]
    items = build_testbank.plan(refs)
    assert len(items) + len(refs) == 110
    pairs = [(i["reference"], i["degradation"]) for i in items]
    assert len(set(pairs)) == len(pairs)
    from collections import Counter

    counts = Counter(i["degradation"] for i in items)
    assert len(counts) == 8 and max(counts.values()) - min(counts.values()) <= 5


def test_christmas_backgrounds_and_demo_credits():
    for sub, key in (("backgrounds", "fonds"), ("demo", "photos")):
        d = ROOT / "photostudio" / "resources" / sub
        items = json.loads((d / "CREDITS.json").read_text(encoding="utf-8"))[key]
        assert items
        for it in items:
            assert (d / it["fichier"]).exists()
            assert it["licence"] in ALLOWED and it["auteur"] not in ("", "inconnu")
