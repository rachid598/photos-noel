import hashlib
import io
import os
import threading
import time

import numpy as np
import pytest
from PIL import Image

from photostudio.batch.runner import BatchRunner, Job
from photostudio.batch.tasks import plan_export_paths, session_from_items, task_export, task_finalize, task_prepare
from photostudio.export.exporter import (ExportError, ExportSettings, build_name, check_output_dir, encode_image,
                                         ensure_not_source, safe_filename, unique_path)
from photostudio.export.sheets import contact_sheets, print_sheet, save_pdf
from photostudio.project.model import Project
from photostudio.qc import checks
from photostudio.testing.synthetic import make_portrait, save_jpeg


def _exif_with_gps():
    ex = Image.Exif()
    ex[0x010F] = "Fabricant"
    ex[0x0112] = 6
    ex.get_ifd(0x8825)[2] = (48.0, 51.0, 0.0)
    return ex.tobytes()


def _rgb(h=60, w=40):
    return np.random.default_rng(0).random((h, w, 3)).astype(np.float32) * 0.8

# ------------------------------------------------------------------ encodage


@pytest.mark.parametrize("fmt,pil_fmt", [("jpeg", "JPEG"), ("png", "PNG"), ("png_alpha", "PNG"), ("tiff", "TIFF"),
                                         ("webp", "WEBP")])
def test_formats_icc_and_dpi(fmt, pil_fmt):
    es = ExportSettings(format=fmt, dpi=300)
    alpha = np.ones((60, 40), np.float32) * 0.5
    data, ext = encode_image(_rgb(), alpha, es)
    im = Image.open(io.BytesIO(data))
    assert im.format == pil_fmt
    assert im.info.get("icc_profile")  # profil sRGB intégré
    if fmt == "png_alpha":
        assert im.mode == "RGBA" and abs(np.asarray(im)[..., 3].mean() - 128) < 2
    if fmt in ("jpeg", "tiff", "png"):
        assert round(im.info["dpi"][0]) == 300


def test_jpeg_quality_affects_size():
    rgb = np.random.default_rng(1).random((200, 200, 3)).astype(np.float32)
    small, _ = encode_image(rgb, None, ExportSettings(format="jpeg", quality=60))
    big, _ = encode_image(rgb, None, ExportSettings(format="jpeg", quality=98))
    assert len(big) > len(small)


def test_metadata_gps_removed_and_orientation_reset():
    exif = _exif_with_gps()
    data, _ = encode_image(_rgb(), None, ExportSettings(keep_metadata=True, strip_gps=True), exif)
    ex = Image.open(io.BytesIO(data)).getexif()
    assert ex.get(0x010F) == "Fabricant"
    assert 0x8825 not in ex
    assert ex.get(0x0112) == 1
    data, _ = encode_image(_rgb(), None, ExportSettings(keep_metadata=False), exif)
    assert len(Image.open(io.BytesIO(data)).getexif()) == 0


def test_resize_modes():
    rgb = _rgb(400, 300)
    d, _ = encode_image(rgb, None, ExportSettings(resize_mode="long_edge", long_edge=200))
    assert Image.open(io.BytesIO(d)).size == (150, 200)
    d, _ = encode_image(rgb, None, ExportSettings(resize_mode="long_edge", long_edge=2000))
    assert Image.open(io.BytesIO(d)).size == (300, 400)  # jamais d'agrandissement implicite
    d, _ = encode_image(rgb, None, ExportSettings(resize_mode="print"), print_size=(1181, 1772))
    assert Image.open(io.BytesIO(d)).size == (1181, 1772)


def test_naming_and_collisions(tmp_path):
    from pathlib import Path

    es = ExportSettings(naming="pattern", pattern="CM1_{n:03d}", start_number=1, prefix="", suffix="")
    assert build_name(es, Path("a.jpg"), 0) == "CM1_001"
    assert build_name(ExportSettings(naming="pattern", pattern="Classe"), Path("x.jpg"), 4) == "Classe_0005"
    assert build_name(ExportSettings(suffix="_retouche"), Path("Zoé.jpg"), 0) == "Zoé_retouche"
    assert safe_filename('a<b>:c?"d|e*') == "a_b__c__d_e_"
    assert safe_filename("CON") == "_CON"
    (tmp_path / "photo.jpg").write_bytes(b"x")
    reserved = set()
    p1 = unique_path(tmp_path, "photo", ".jpg", reserved)
    p2 = unique_path(tmp_path, "photo", ".jpg", reserved)
    assert p1.name == "photo_2.jpg" and p2.name == "photo_3.jpg"


def test_never_overwrite_originals(tmp_path):
    src = tmp_path / "orig.jpg"
    src.write_bytes(b"x")
    with pytest.raises(ExportError):
        check_output_dir(tmp_path, [src])
    with pytest.raises(ExportError):
        ensure_not_source(src, {os.path.normcase(os.path.abspath(src))})
    with pytest.raises(ExportError):
        check_output_dir("", [src])
    out = check_output_dir(tmp_path / "export", [src])
    assert out.is_dir()


def test_sheets(tmp_path):
    im = Image.new("RGB", (800, 1000), (200, 100, 50))
    page = print_sheet(im, "4x9x13", dpi=150)
    assert page.size == (1240, 1754)
    pages = contact_sheets([(f"élève {i}.jpg", im) for i in range(35)], "Classe", cols=5, rows=6, dpi=72)
    assert len(pages) == 2
    save_pdf(pages, tmp_path / "planche.pdf", 72)
    assert (tmp_path / "planche.pdf").read_bytes()[:4] == b"%PDF"

# ------------------------------------------------------------------ file d'attente


def test_runner_isolates_errors_and_reports_progress():
    def ok(x):
        return x * 2

    def boom(_x):
        raise ValueError("échec simulé")

    jobs = [Job(str(i), boom if i == 3 else ok, (i,)) for i in range(10)]
    results, progress = {}, []
    BatchRunner(3).run(jobs, on_result=lambda j, r, e, p: (results.__setitem__(j, (r, e)), progress.append(p)))
    assert len(results) == 10
    assert isinstance(results["3"][1], ValueError)
    assert results["4"][0] == 8
    assert progress[-1].done == 10 and progress[-1].errors == 1


def test_runner_pause_resume_cancel():
    r = BatchRunner(2)
    started = []

    def slow(i):
        time.sleep(0.05)
        return i

    jobs = [Job(str(i), slow, (i,)) for i in range(40)]
    r.pause()
    t = threading.Thread(target=r.run, args=(jobs,), kwargs={"on_start": started.append})
    t.start()
    time.sleep(0.3)
    assert started == []  # en pause : rien ne démarre
    r.resume()
    time.sleep(0.3)
    r.cancel()
    t.join(5)
    assert not t.is_alive()
    assert 0 < len(started) < 40


@pytest.mark.slow
def test_large_batch_runner():
    """1 000 tâches légères : pas de fuite, ordre de résultats complet."""
    jobs = [Job(str(i), lambda i: i, (i,)) for i in range(1000)]
    seen = set()
    BatchRunner(4).run(jobs, on_result=lambda j, r, e, p: seen.add(j))
    assert len(seen) == 1000

# ------------------------------------------------------------------ bout en bout


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_end_to_end_processing_preserves_originals(photo_dir, tmp_path):
    pr = Project(name="Test")
    assert pr.add_files([photo_dir]) == 5
    assert pr.add_files([photo_dir]) == 0  # pas de doublon
    hashes = {p.path: _sha(__import__("pathlib").Path(p.path)) for p in pr.photos}
    mtimes = {p.path: os.stat(p.path).st_mtime_ns for p in pr.photos}
    s = pr.settings
    s.background.background_id = "noel-lumieres"
    s.crop.ratio = "10x15"
    for p in pr.photos:
        p.prepared = task_prepare(p.id, p.path, str(pr.cache), s.to_dict(), p.edits)["prepared"]
    s.session = session_from_items(pr.photos)
    for p in pr.photos:
        r = task_finalize(p.id, p.path, str(pr.cache), s.to_dict(), p.prepared, p.edits)
        assert os.path.exists(r["thumb"])
        assert isinstance(r["issues"], list)
    es = ExportSettings(output_dir=str(tmp_path / "export été"), format="jpeg", resize_mode="print", dpi=300,
                        keep_metadata=True)
    out = check_output_dir(es.output_dir, [p.path for p in pr.photos])
    paths = plan_export_paths(pr.photos, es, out)
    srcs = {os.path.normcase(os.path.abspath(p.path)) for p in pr.photos}
    for p in pr.photos:
        task_export(p.id, p.path, s.to_dict(), p.prepared, p.edits, es.to_dict(), str(paths[p.id]), srcs)
    files = sorted(out.iterdir())
    assert len(files) == 5
    for f in files:
        im = Image.open(f)
        assert im.size == (1181, 1772)
        assert 0x8825 not in im.getexif()
    # les originaux sont strictement inchangés
    for path, h in hashes.items():
        assert _sha(__import__("pathlib").Path(path)) == h
        assert os.stat(path).st_mtime_ns == mtimes[path]
    # projet : sauvegarde / reprise
    pr.photos[0].status = "running"
    f = pr.save(tmp_path / "projet.psproj")
    pr2 = Project.load(f)
    assert len(pr2.photos) == 5 and pr2.photos[0].status == "done"
    assert pr2.settings.background.background_id == "noel-lumieres"


def test_transparent_png_export(photo_dir, tmp_path):
    pr = Project()
    pr.add_files([photo_dir])
    p = pr.photos[0]
    s = pr.settings
    s.background.background_id = "transparent"
    p.prepared = task_prepare(p.id, p.path, str(pr.cache), s.to_dict(), p.edits)["prepared"]
    es = ExportSettings(format="png_alpha", output_dir=str(tmp_path / "out"))
    dest = tmp_path / "out" / "x.png"
    task_export(p.id, p.path, s.to_dict(), p.prepared, p.edits, es.to_dict(), str(dest), set())
    a = np.asarray(Image.open(dest))[..., 3]
    assert a.min() == 0 and a.max() == 255


def test_corrupted_file_in_batch_is_isolated(photo_dir, tmp_path):
    bad = photo_dir / "corrompue.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0garbage")
    pr = Project()
    pr.add_files([photo_dir])
    s = pr.settings
    jobs = [Job(p.id, task_prepare, (p.id, p.path, str(pr.cache), s.to_dict(), p.edits)) for p in pr.photos]
    res = {}
    BatchRunner(2).run(jobs, on_result=lambda j, r, e, pg: res.__setitem__(j, e))
    errs = [e for e in res.values() if e is not None]
    assert len(errs) == 1 and "corrompue" in str(errs[0])


def test_qc_flags():
    from photostudio.core.analysis import Analysis

    an = Analysis(face_sharpness=0.001, exposure_ev=1.8, clip_high=0.1)
    codes = {i.code for i in checks.check_prepared(an, [], 640, 480)}
    assert {"flou", "exposition", "resolution", "visage"} <= codes
    assert checks.summarize(checks.check_prepared(an, [], 640, 480))
    a = np.zeros((100, 100), np.float32)
    assert any(i.code == "detourage" for i in checks.check_matte(a, "chroma"))
    assert {i.code for i in checks.check_crop(["head_cut"])} == {"cadrage"}


def test_blur_detection_on_synthetic_portrait():
    import cv2

    from photostudio.core.analysis import analyze
    from photostudio.core.color import srgb_to_linear
    from photostudio.crop.faces import detect_faces

    img, a = make_portrait(1200, 1500)
    sharp = srgb_to_linear(img / 255.0)
    blurred = srgb_to_linear(cv2.GaussianBlur(img, (0, 0), 6) / 255.0)
    f = detect_faces(sharp)
    s1 = analyze(sharp, a, f)
    s2 = analyze(blurred, a, f)
    flou1 = any(i.code == "flou" for i in checks.check_prepared(s1, f, 1200, 1500))
    flou2 = any(i.code == "flou" for i in checks.check_prepared(s2, f, 1200, 1500))
    assert not flou1 and flou2


def test_save_jpeg_helper(tmp_path):
    img, _ = make_portrait(100, 120)
    save_jpeg(tmp_path / "t.jpg", img)
    assert Image.open(tmp_path / "t.jpg").size == (100, 120)


@pytest.mark.slow
def test_import_1000_photos_project(tmp_path):
    """Lot volumineux : import de 1 000 fichiers sans charger les images en mémoire."""
    d = tmp_path / "lot volumineux"
    d.mkdir()
    sub = d / "sous-dossier"
    sub.mkdir()
    buf = io.BytesIO()
    Image.new("RGB", (32, 40), (120, 90, 70)).save(buf, "JPEG")
    data = buf.getvalue()
    for i in range(1000):
        ((sub if i % 2 else d) / f"élève_{i:04d}.jpg").write_bytes(data)
    pr = Project()
    t = time.time()
    assert pr.add_files([d], recursive=False) == 500
    assert pr.add_files([d], recursive=True) == 500
    assert time.time() - t < 30
    f = pr.save(tmp_path / "gros.psproj")
    assert len(Project.load(f).photos) == 1000
