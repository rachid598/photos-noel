"""Fenêtre principale de PhotoStudio École."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..background.library import BackgroundLibrary
from ..core.imageio import SUPPORTED_EXTENSIONS
from ..core.pipeline import SessionStats
from ..matting import ai
from ..matting.chroma import screen_from_color
from ..matting.engine import Stroke
from ..presets.builtin import PresetManager
from ..project.model import Project, clear_all_temporary_data
from ..render import PhotoEdits
from ..utils.paths import backgrounds_dir, presets_dir, resource_path, settings_path
from ..utils.system import recommended_workers
from .dialogs import AboutDialog, ExportDialog, SheetsDialog
from .gallery import ROLE_ITEM, GalleryView, PhotoFilterModel, PhotoListModel
from .icons import app_icon, icon
from .panels import SettingsPanel
from .theme import apply_theme, colors
from .viewer import ImageViewer
from .workers import BatchController, PreviewRequest, PreviewService

log = logging.getLogger(__name__)

PHASES = {"prepare": "Analyse et détourage", "finalize": "Retouche et contrôle qualité",
          "export": "Exportation", "sheets": "Création des planches"}


def load_prefs() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_prefs(p: dict) -> None:
    try:
        settings_path().write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


class MainWindow(QMainWindow):
    def __init__(self, project_path: str | None = None):
        super().__init__()
        self.prefs = load_prefs()
        self.theme = self.prefs.get("theme", "sombre")
        self.c = apply_theme(QApplication.instance(), self.theme)
        self.setWindowTitle("PhotoStudio École")
        self.setWindowIcon(app_icon())
        self.setAcceptDrops(True)
        self.presets = PresetManager(presets_dir())
        self.backgrounds = BackgroundLibrary(backgrounds_dir())
        self.preview = PreviewService()
        self.preview.ready.connect(self._on_preview)
        self.preview.failed.connect(self._on_preview_failed)
        self.preview.prepared.connect(self._on_preview_prepared)
        self.batch = BatchController(int(self.prefs.get("workers", recommended_workers())))
        self.batch.phaseStarted.connect(self._on_phase)
        self.batch.photoStarted.connect(self._on_photo_started)
        self.batch.photoDone.connect(self._on_photo_done)
        self.batch.progress.connect(self._on_progress)
        self.batch.sessionReady.connect(self._on_session)
        self.batch.finished.connect(self._on_batch_finished)
        self.batch.pausedChanged.connect(self._on_paused)
        self._gen = 0
        self.current_id: str | None = None
        self._dirty = False
        self._build_ui()
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self._request_preview)
        self.autosave = QTimer(self)
        self.autosave.timeout.connect(self.save_project_silent)
        self.autosave.start(20000)
        self.project = Project()
        path = project_path or self.prefs.get("last_project")
        if path and Path(path).exists():
            try:
                self.project = Project.load(path)
            except Exception as exc:
                log.warning("Projet illisible : %s", exc)
        self._load_project(self.project)
        self.resize(1480, 900)
        if not ai.is_available():
            QTimer.singleShot(800, self._warn_no_model)

    # ------------------------------------------------------------------ UI
    def _act(self, text, ic=None, slot=None, shortcut=None, tip=None, checkable=False) -> QAction:
        a = QAction(text, self)
        if ic:
            a.setIcon(icon(ic, self.c["text"]))
            a.setProperty("icon_name", ic)
        if slot:
            a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        a.setCheckable(checkable)
        return a

    def _build_ui(self):
        tb = QToolBar("Outils")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.toolbar = tb
        self.a_add = self._act("Photos", "add_photo", self.add_photos, "Ctrl+O", "Importer des photos")
        self.a_folder = self._act("Dossier", "folder", lambda: self.add_folder(False), None, "Importer un dossier")
        self.a_process = self._act("Traiter", "play", self.process, "Ctrl+R", "Traiter toutes les photos")
        self.a_pause = self._act("Pause", "pause", self.toggle_pause, None, "Mettre en pause / reprendre")
        self.a_cancel = self._act("Annuler", "stop", self.cancel_batch, None, "Annuler le traitement en cours")
        self.a_retry = self._act("Relancer les échecs", "retry", self.retry_failed, None,
                                 "Traiter à nouveau les photos en erreur")
        self.a_export = self._act("Exporter", "export", self.export, "Ctrl+E", "Exporter les photos finales")
        for a in (self.a_add, self.a_folder):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_process, self.a_pause, self.a_cancel, self.a_retry):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.a_export)
        tb.addSeparator()
        self.view_group = QActionGroup(self)
        self.view_actions = {}
        for mode, text, ic, tip in ((ImageViewer.MODE_SPLIT, "Avant/après", "compare",
                                     "Comparaison avec séparateur déplaçable"),
                                    (ImageViewer.MODE_AFTER, "Après", "check", "Résultat seul"),
                                    (ImageViewer.MODE_BEFORE, "Avant", "open", "Photo d'origine"),
                                    (ImageViewer.MODE_MASK, "Masque", "mask", "Visualiser le détourage")):
            a = self._act(text, ic, None, None, tip, checkable=True)
            a.triggered.connect(lambda _c=False, m=mode: self.set_view_mode(m))
            self.view_group.addAction(a)
            tb.addAction(a)
            self.view_actions[mode] = a
        self.view_actions[ImageViewer.MODE_SPLIT].setChecked(True)
        tb.addAction(self._act("Ajuster", "zoom_fit", lambda: self.viewer.fit(), "Ctrl+0", "Ajuster à la fenêtre"))
        tb.addAction(self._act("100 %", "zoom_100", lambda: self.viewer.zoom_100(), "Ctrl+1", "Taille réelle"))
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding,
                             spacer.sizePolicy().verticalPolicy().Preferred)
        tb.addWidget(spacer)
        self.adv_btn = QToolButton()
        self.adv_btn.setText("Mode avancé")
        self.adv_btn.setCheckable(True)
        self.adv_btn.setIcon(icon("settings", self.c["text"]))
        self.adv_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.adv_btn.setToolTip("Afficher les réglages photographiques détaillés, le détourage manuel et le cadrage fin.")
        self.adv_btn.toggled.connect(self.set_advanced)
        tb.addWidget(self.adv_btn)
        self.theme_btn = QToolButton()
        self.theme_btn.setIcon(icon("sun" if self.theme == "sombre" else "moon", self.c["text"]))
        self.theme_btn.setToolTip("Basculer entre thème clair et sombre")
        self.theme_btn.clicked.connect(self.toggle_theme)
        tb.addWidget(self.theme_btn)

        # galerie
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 0, 6)
        row = QHBoxLayout()
        self.filter_combo = QComboBox()
        for k, lab in PhotoFilterModel.FILTERS.items():
            self.filter_combo.addItem(lab, k)
        self.filter_combo.setToolTip("Afficher seulement certaines photos (ex. : « À vérifier »).")
        self.sort_combo = QComboBox()
        for k, lab in PhotoFilterModel.SORTS.items():
            self.sort_combo.addItem("Tri : " + lab, k)
        row.addWidget(self.filter_combo, 1)
        row.addWidget(self.sort_combo, 1)
        lv.addLayout(row)
        self.model = PhotoListModel(self)
        self.proxy = PhotoFilterModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.sort(0)
        self.gallery = GalleryView(self.c)
        self.gallery.setModel(self.proxy)
        self.gallery.selectionModel().currentChanged.connect(self._on_current)
        self.gallery.setContextMenuPolicy(Qt.ActionsContextMenu)
        rm = self._act("Retirer du projet", "trash", self.remove_selected, "Delete",
                       "Retire les photos du projet (les fichiers ne sont pas supprimés)")
        self.gallery.addAction(rm)
        self.gallery.addAction(self._act("Marquer comme vérifiée", "check", self.validate_selected))
        lv.addWidget(self.gallery, 1)
        self.filter_combo.currentIndexChanged.connect(lambda: self.proxy.set_filter(self.filter_combo.currentData()))
        self.sort_combo.currentIndexChanged.connect(lambda: self.proxy.set_sort(self.sort_combo.currentData()))
        left.setMinimumWidth(200)

        # visionneuse
        self.viewer = ImageViewer()
        self.viewer.bg_color = self._qcolor(self.c["viewer"])
        self.viewer.strokeFinished.connect(self._on_stroke)
        self.viewer.colorPicked.connect(self._on_pick)

        # panneau
        self.panel = SettingsPanel(self.presets, self.backgrounds)
        p = self.panel
        p.addPhotos.connect(self.add_photos)
        p.loadDemo.connect(self.load_demo)
        p.addFolder.connect(self.add_folder)
        p.processRequested.connect(self.process)
        p.exportRequested.connect(self.export)
        p.sheetsRequested.connect(self.sheets)
        p.globalChanged.connect(self._on_global_changed)
        p.editsChanged.connect(self._on_edits_changed)
        p.toolChanged.connect(self._on_tool)
        p.applyToSelection.connect(lambda: self.apply_edits(all_photos=False))
        p.applyToAll.connect(lambda: self.apply_edits(all_photos=True))
        p.resetEdits.connect(self.reset_edits)
        p.clearStrokes.connect(self.clear_strokes)
        p.importBackground.connect(self.import_background)
        p.pickerRequested.connect(lambda: self._on_tool("picker"))
        p.savePreset.connect(self.save_preset)
        p.importPreset.connect(self.import_preset)
        p.exportPreset.connect(self.export_preset)
        p.copyStyle.connect(self.copy_style)
        p.validatePhoto.connect(self.validate_selected)
        p.brushSizeChanged.connect(lambda v: setattr(self.viewer, "brush", v))

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.viewer)
        split.addWidget(p)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([330, 800, 360])
        self.setCentralWidget(split)

        # barre d'état
        sb = self.statusBar()
        self.status_label = QLabel("Prêt.")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(360)
        self.progress.setVisible(False)
        self.eta_label = QLabel("")
        self.eta_label.setObjectName("muted")
        sb.addWidget(self.status_label, 1)
        sb.addPermanentWidget(self.eta_label)
        sb.addPermanentWidget(self.progress)
        self._build_menus()
        self._set_running(False)

    def _qcolor(self, hex_):
        from PySide6.QtGui import QColor

        return QColor(hex_)

    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&Fichier")
        m.addAction(self._act("Nouveau projet", None, self.new_project, "Ctrl+N"))
        m.addAction(self._act("Ouvrir un projet…", "open", self.open_project, "Ctrl+Shift+O"))
        m.addAction(self._act("Enregistrer le projet sous…", "save", self.save_project_as, "Ctrl+Shift+S"))
        m.addSeparator()
        m.addAction(self.a_add)
        m.addAction(self._act("Importer un dossier…", "folder", lambda: self.add_folder(False)))
        m.addAction(self._act("Importer un dossier et ses sous-dossiers…", "folder", lambda: self.add_folder(True)))
        m.addAction(self._act("Charger les photos de démonstration", "add_photo", self.load_demo))
        m.addSeparator()
        m.addAction(self.a_export)
        m.addAction(self._act("Planches d'impression…", "sheet", self.sheets))
        m.addSeparator()
        m.addAction(self._act("Quitter", None, self.close, "Ctrl+Q"))
        m = mb.addMenu("&Édition")
        m.addAction(self._act("Tout sélectionner", None, lambda: self.gallery.selectAll(), "Ctrl+A"))
        m.addAction(self._act("Appliquer les réglages de la photo à la sélection", None,
                              lambda: self.apply_edits(False)))
        m.addAction(self._act("Appliquer les réglages de la photo à tout le lot", None,
                              lambda: self.apply_edits(True)))
        m.addAction(self._act("Réinitialiser la photo", None, self.reset_edits))
        m.addSeparator()
        m.addAction(self._act("Nombre de traitements simultanés…", None, self.set_workers))
        m = mb.addMenu("&Confidentialité")
        m.addAction(self._act("Supprimer les données temporaires de ce projet", "trash", self.clear_project_cache))
        m.addAction(self._act("Supprimer toutes les données temporaires", "trash", self.clear_all_cache))
        m.addAction(self._act("Où sont stockées mes données ?", "help", self.show_data_info))
        m = mb.addMenu("&Aide")
        m.addAction(self._act("Guide rapide", "help", self.show_help, "F1"))
        m.addAction(self._act("À propos et licences", None, self.show_about))

    # ------------------------------------------------------------ projet
    def _load_project(self, pr: Project):
        self.project = pr
        self.model.set_items(pr.photos, pr.cache)
        for it in pr.photos:
            if it.status == "done":
                tp = pr.cache / "apres" / f"{it.id}.jpg"
                if tp.exists():
                    self.model.after[it.id] = self._pixmap(tp)
        self.panel.load_project(pr)
        self.preview.invalidate()
        self.viewer.set_images(None)
        self.viewer.set_message("Glissez-déposez vos photos ou un dossier ici\n\nou utilisez « Photos » / « Dossier »")
        self._update_counts()
        self._update_title()
        if pr.photos:
            self.gallery.setCurrentIndex(self.proxy.index(0, 0))

    def _pixmap(self, path):
        from PySide6.QtGui import QPixmap

        return QPixmap(str(path))

    def _update_title(self):
        self.setWindowTitle(f"PhotoStudio École — {self.project.name}")

    def _update_counts(self):
        ps = self.project.photos
        self.panel.update_counts(len(ps), sum(1 for p in ps if p.review and not p.validated),
                                 sum(1 for p in ps if p.status == "error"), sum(1 for p in ps if p.status == "done"))
        self.a_retry.setEnabled(any(p.status == "error" for p in ps) and not self.batch.running)

    def mark_dirty(self):
        self._dirty = True
        self.project.touch()

    def save_project_silent(self):
        if not self._dirty and self.project.path:
            return
        if not self.project.photos and not self.project.path:
            return
        try:
            path = self.project.save()
            self.prefs["last_project"] = str(path)
            save_prefs(self.prefs)
            self._dirty = False
        except Exception as exc:
            log.warning("Sauvegarde automatique impossible : %s", exc)

    def new_project(self):
        if self.batch.running:
            return self._busy_msg()
        self.save_project_silent()
        name, ok = QInputDialog.getText(self, "Nouveau projet", "Nom du projet (ex. : École Jules Ferry — CE2) :")
        if not ok:
            return
        pr = Project(name=name.strip() or "Nouveau projet")
        self._load_project(pr)
        self.mark_dirty()

    def open_project(self):
        if self.batch.running:
            return self._busy_msg()
        from ..utils.paths import projects_dir

        f, _ = QFileDialog.getOpenFileName(self, "Ouvrir un projet", str(projects_dir()),
                                           "Projets PhotoStudio (*.psproj)")
        if not f:
            return
        self.save_project_silent()
        try:
            self._load_project(Project.load(f))
        except Exception as exc:
            QMessageBox.warning(self, "Projet illisible", str(exc))

    def save_project_as(self):
        f, _ = QFileDialog.getSaveFileName(self, "Enregistrer le projet", self.project.name + ".psproj",
                                           "Projets PhotoStudio (*.psproj)")
        if f:
            self.project.save(f)
            self.prefs["last_project"] = f
            save_prefs(self.prefs)

    # ------------------------------------------------------------ import
    def add_photos(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS)) + " " + \
            " ".join(f"*{e.upper()}" for e in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(self, "Importer des photos", self.prefs.get("last_dir", str(Path.home())),
                                                f"Images ({exts})")
        if files:
            self.prefs["last_dir"] = str(Path(files[0]).parent)
            self._import(files, False)

    def load_demo(self):
        """Copie les photos de démonstration (libres de droits) puis les importe."""
        from ..demo import install_demo_photos

        try:
            folder = install_demo_photos()
        except Exception as exc:
            QMessageBox.warning(self, "Photos de démonstration", f"Impossible de charger les photos : {exc}")
            return
        self._import([str(folder)], False)
        self.status_label.setText("Photos de démonstration chargées (crédits : menu Aide → À propos).")

    def add_folder(self, recursive: bool = False):
        d = QFileDialog.getExistingDirectory(self, "Importer un dossier", self.prefs.get("last_dir", str(Path.home())))
        if d:
            self.prefs["last_dir"] = d
            self._import([d], recursive)

    def _import(self, paths, recursive):
        if self.batch.running:
            return self._busy_msg()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n = self.project.add_files(paths, recursive)
        finally:
            QApplication.restoreOverrideCursor()
        self.model.set_items(self.project.photos, self.project.cache)
        self._restore_after_thumbs()
        self._update_counts()
        self.mark_dirty()
        self.status_label.setText(f"{n} photo(s) importée(s)." if n else "Aucune nouvelle photo trouvée.")
        if n and self.current_id is None:
            self.gallery.setCurrentIndex(self.proxy.index(0, 0))

    def _restore_after_thumbs(self):
        for it in self.project.photos:
            if it.status == "done":
                tp = self.project.cache / "apres" / f"{it.id}.jpg"
                if tp.exists():
                    self.model.after[it.id] = self._pixmap(tp)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if paths:
            self._import(paths, self.panel.recursive.isChecked() or any(Path(p).is_dir() for p in paths))

    def remove_selected(self):
        ids = self._selected_ids()
        if not ids or self.batch.running:
            return
        if QMessageBox.question(self, "Retirer du projet",
                                f"Retirer {len(ids)} photo(s) du projet ?\n(Les fichiers originaux ne sont pas supprimés.)") \
                != QMessageBox.Yes:
            return
        self.project.remove(set(ids))
        self.model.set_items(self.project.photos, self.project.cache)
        self._restore_after_thumbs()
        self.current_id = None
        self.viewer.set_images(None)
        self._update_counts()
        self.mark_dirty()

    # ------------------------------------------------------------ sélection & aperçu
    def _selected_ids(self) -> list[str]:
        out = []
        for idx in self.gallery.selectionModel().selectedIndexes():
            it = idx.data(ROLE_ITEM)
            if it:
                out.append(it.id)
        return out

    def _current_item(self):
        return self.project.by_id(self.current_id) if self.current_id else None

    def _on_current(self, cur, _prev):
        it = cur.data(ROLE_ITEM) if cur.isValid() else None
        self.current_id = it.id if it else None
        self.panel.set_photo(it)
        self.viewer.set_images(None, keep_view=False)
        if it:
            self.viewer.set_message("Chargement…")
            self.schedule_preview(0)

    def schedule_preview(self, delay=150):
        self.preview_timer.start(delay)

    def _uncropped(self) -> bool:
        return self.viewer.mode == ImageViewer.MODE_MASK or self.viewer.tool is not None

    def _request_preview(self):
        it = self._current_item()
        if not it:
            return
        self._gen += 1
        self.viewer.set_busy(True)
        self.preview.request(PreviewRequest(
            gen=self._gen, pid=it.id, path=it.path, prepared=it.prepared, prepared_key=it.prep_key,
            edits=dict(it.edits), settings=self.project.settings.to_dict(), uncropped=self._uncropped(),
            cache_dir=str(self.project.cache), want_mask=self.viewer.mode == ImageViewer.MODE_MASK))

    def _on_preview(self, gen, pid, after, before, mask, info):
        if pid != self.current_id:
            return
        if gen == self._gen:
            self.viewer.set_busy(False)
        self.viewer.set_images(after, before, mask)
        it = self._current_item()
        meth = {"hybrid": "hybride", "chroma": "fond vert/bleu", "ai": "IA", "none": "aucun", "source": "transparence"}
        if it:
            w, h = info.get("size", (0, 0))
            self.status_label.setText(f"{it.name} — {w} × {h} px — détourage : {meth.get(info.get('method'), '-')}")

    def _on_preview_failed(self, gen, pid, msg):
        if pid == self.current_id:
            self.viewer.set_busy(False)
            self.viewer.set_images(None)
            self.viewer.set_message(msg)
            it = self._current_item()
            if it:
                it.status, it.error = "error", msg
                self.model.item_changed(it.id)
                self._update_counts()

    def _on_preview_prepared(self, pid, prep, key):
        it = self.project.by_id(pid)
        if it:
            it.prepared, it.prep_key = prep, key
            self.mark_dirty()

    def set_view_mode(self, mode):
        prev_unc = self._uncropped()
        self.viewer.set_mode(mode)
        self.view_actions[mode].setChecked(True)
        if self._uncropped() != prev_unc or mode == ImageViewer.MODE_MASK:
            self.schedule_preview(0)

    # ------------------------------------------------------------ réglages
    def _on_global_changed(self):
        self.mark_dirty()
        self.schedule_preview()

    def _on_edits_changed(self):
        self.mark_dirty()
        self.schedule_preview()

    def set_advanced(self, adv: bool):
        self.panel.set_advanced(adv)
        if not adv:
            self.panel.reset_tools()
            self._on_tool(None)

    def _on_tool(self, tool):
        prev = self._uncropped()
        self.viewer.set_tool(tool)
        if tool == "picker":
            self.status_label.setText("Cliquez sur la couleur du fond dans la photo.")
        if prev != self._uncropped():
            self.schedule_preview(0)

    def _on_stroke(self, mode, pts, radius):
        it = self._current_item()
        if not it:
            return
        e = it.get_edits()
        e.strokes.append(Stroke(mode=mode, points=pts, radius=radius))
        it.set_edits(e)
        self.mark_dirty()
        self.schedule_preview(0)

    def _on_pick(self, x, y):
        it = self._current_item()
        self.viewer.set_tool(None)
        if not it:
            return
        col = self.preview.sample_color(it.path, x, y)
        if col:
            kind = screen_from_color(col)
            self.panel.set_screen(kind)
            self.status_label.setText(f"Fond {'bleu' if kind == 'blue' else 'vert'} sélectionné.")

    def clear_strokes(self):
        it = self._current_item()
        if it:
            e = it.get_edits()
            e.strokes = []
            it.set_edits(e)
            self.mark_dirty()
            self.schedule_preview(0)

    def apply_edits(self, all_photos: bool):
        src = self._current_item()
        if not src:
            return
        e = src.get_edits()
        targets = self.project.photos if all_photos else [self.project.by_id(i) for i in self._selected_ids()]
        n = 0
        for t in targets:
            if t is None or t.id == src.id:
                continue
            te = t.get_edits()
            te.adjustments = e.adjustments
            te.crop_adjust = e.crop_adjust
            te.matting = dict(e.matting)
            t.set_edits(te)
            n += 1
        self.mark_dirty()
        self.status_label.setText(f"Réglages appliqués à {n} photo(s). Cliquez sur « Traiter » pour mettre à jour.")

    def reset_edits(self):
        it = self._current_item()
        if it:
            it.set_edits(PhotoEdits())
            self.panel.set_photo(it)
            self.mark_dirty()
            self.schedule_preview(0)

    def validate_selected(self):
        ids = self._selected_ids() or ([self.current_id] if self.current_id else [])
        for i in ids:
            it = self.project.by_id(i)
            if it:
                it.validated = True
                self.model.item_changed(i)
        self.panel.set_photo(self._current_item())
        self._update_counts()
        self.mark_dirty()

    # ------------------------------------------------------------ presets & fonds
    def save_preset(self):
        name, ok = QInputDialog.getText(self, "Enregistrer le style", "Nom du nouveau style :")
        if not ok or not name.strip():
            return
        base = self.presets.get(self.project.preset_id)
        p = base.copy(name=name.strip(), description="Style personnalisé")
        p.params = type(p.params).from_dict(self.project.settings.preset.to_dict())
        p = self.presets.save_user(p)
        self.project.preset_id = p.id
        self.panel.fill_presets()
        self.status_label.setText(f"Style « {p.name} » enregistré.")

    def import_preset(self):
        f, _ = QFileDialog.getOpenFileName(self, "Importer un style", str(Path.home()), "Styles (*.json)")
        if not f:
            return
        try:
            p = self.presets.import_file(f)
        except Exception as exc:
            QMessageBox.warning(self, "Import impossible", str(exc))
            return
        self.panel.fill_presets()
        self.status_label.setText(f"Style « {p.name} » importé.")

    def copy_style(self):
        f, _ = QFileDialog.getOpenFileName(self, "Photo de référence", self.prefs.get("last_dir", str(Path.home())),
                                           "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp *.heic)")
        if not f:
            return
        from ..core.imageio import load_image
        from ..core.style_ref import style_signature

        try:
            sig = style_signature(load_image(f, max_size=1024).rgb)
        except Exception as exc:
            QMessageBox.warning(self, "Photo de référence", str(exc))
            return
        pp = self.project.settings.preset
        pp.look, pp.style_ref, pp.look_strength = "reference", sig, 0.8
        self.panel.reload_preset_params()
        self.mark_dirty()
        self.schedule_preview(0)
        self.status_label.setText("Style de référence appliqué. Enregistrez-le dans l'onglet Style pour le réutiliser.")

    def export_preset(self):
        p = self.presets.get(self.project.preset_id)
        f, _ = QFileDialog.getSaveFileName(self, "Exporter le style", f"{p.id}.json", "Styles (*.json)")
        if f:
            cur = p.copy()
            cur.params = type(p.params).from_dict(self.project.settings.preset.to_dict())
            cur.save(f)

    def import_background(self):
        f, _ = QFileDialog.getOpenFileName(self, "Importer un fond", str(Path.home()),
                                           "Images (*.jpg *.jpeg *.png *.tif *.tiff *.webp)")
        if not f:
            return
        try:
            spec = self.backgrounds.import_image(f)
        except Exception as exc:
            QMessageBox.warning(self, "Fond illisible", str(exc))
            return
        self.panel.select_background(spec.id)

    # ------------------------------------------------------------ traitement
    def _snapshots(self, items=None):
        return [{"id": p.id, "path": p.path, "mtime": p.mtime, "prepared": p.prepared, "prep_key": p.prep_key,
                 "edits": dict(p.edits)} for p in (items if items is not None else self.project.photos)]

    def _busy_msg(self):
        QMessageBox.information(self, "Traitement en cours", "Patientez ou annulez le traitement en cours.")

    def process(self, only_ids=None):
        if not self.project.photos:
            return
        if self.batch.running:
            return self._busy_msg()
        missing = [p for p in self.project.photos if not Path(p.path).exists()]
        for p in missing:
            p.status, p.error = "error", "Fichier original introuvable (déplacé ou supprimé ?)"
        ids = only_ids
        if missing:
            ok = {p.id for p in self.project.photos if p not in missing}
            ids = ok if ids is None else (set(ids) & ok)
        for p in self.project.photos:
            if (ids is None or p.id in ids) and p not in missing:
                p.status = "queued"
                p.error = None
        self.model.refresh()
        self.batch.process(self._snapshots(), self._settings_copy(), str(self.project.cache), ids)
        self._set_running(True)

    def _settings_copy(self):
        from ..render import RenderSettings

        return RenderSettings.from_dict(self.project.settings.to_dict())

    def retry_failed(self):
        ids = {p.id for p in self.project.photos if p.status == "error"}
        if ids:
            self.process(ids)

    def toggle_pause(self):
        if not self.batch.running:
            return
        if self.batch.runner and self.batch.runner.paused:
            self.batch.resume()
        else:
            self.batch.pause()

    def _on_paused(self, paused):
        self.a_pause.setText("Reprendre" if paused else "Pause")
        self.a_pause.setIcon(icon("play" if paused else "pause", self.c["text"]))
        if paused:
            self.status_label.setText("En pause : les photos en cours se terminent, puis le traitement attend.")

    def cancel_batch(self):
        if self.batch.running:
            self.batch.cancel()
            self.status_label.setText("Annulation… (les photos en cours se terminent)")

    def _set_running(self, running: bool):
        self.a_pause.setEnabled(running)
        self.a_cancel.setEnabled(running)
        self.a_process.setEnabled(not running)
        self.a_export.setEnabled(not running)
        self.panel.process_btn.setEnabled(not running and bool(self.project.photos) if hasattr(self, "project") else False)
        self.panel.export_btn.setEnabled(not running and bool(self.project.photos) if hasattr(self, "project") else False)
        self.progress.setVisible(running)
        if not running:
            self.eta_label.setText("")
            self.a_pause.setText("Pause")
            self.a_pause.setIcon(icon("pause", self.c["text"]))
        self.a_retry.setEnabled(not running and hasattr(self, "project") and any(p.status == "error" for p in self.project.photos))

    def _on_phase(self, phase, total):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(0)
        self.progress.setFormat(f"{PHASES.get(phase, phase)} : %v / %m")
        self._phase_t0 = time.monotonic()

    def _on_photo_started(self, pid):
        it = self.project.by_id(pid)
        if it:
            it.status = "running"
            self.model.item_changed(pid)

    def _on_photo_done(self, phase, pid, res, err):
        it = self.project.by_id(pid)
        if not it:
            return
        if err:
            it.status, it.error = "error", err
        elif phase == "prepare":
            it.prepared, it.prep_key = res["prepared"], res["prep_key"]
            it.status = "queued"
        elif phase == "finalize":
            it.status, it.error = "done", None
            it.issues = res["issues"]
            was_review = it.review
            it.review = bool(res["review"])
            if it.review and not was_review:
                it.validated = False
            self.model.set_after(pid, res.get("thumb"))
        elif phase == "export":
            it.status = "done"
            it.exported = res.get("path")
        elif phase == "sheets":
            it.status = "done"
        self.model.item_changed(pid)
        if pid == self.current_id:
            self.panel.set_photo(it)
            if phase == "prepare":
                self.preview.invalidate()
        self.mark_dirty()

    def _on_progress(self, phase, done, total, eta):
        self.progress.setValue(done)
        if eta is not None and done < total:
            m, s = divmod(int(eta), 60)
            self.eta_label.setText(f"Temps restant estimé : {m} min {s:02d} s" if m else f"Temps restant estimé : {s} s")
        self.status_label.setText(f"{PHASES.get(phase, phase)}… {done}/{total}")

    def _on_session(self, d):
        self.project.settings.session = SessionStats.from_dict(d)
        self.preview.invalidate()

    def _on_batch_finished(self, msg, cancelled):
        for p in self.project.photos:
            if p.status in ("queued", "running"):  # non finalisée (annulation) : à reprendre
                p.status = "new"
        self._set_running(False)
        self.model.refresh()
        self._update_counts()
        self.status_label.setText(msg)
        self.save_project_silent()
        self.schedule_preview(0)
        n_review = sum(1 for p in self.project.photos if p.review and not p.validated)
        if not cancelled and n_review and "Traitement terminé" in msg:
            self.filter_combo.setToolTip(f"{n_review} photo(s) à vérifier : choisissez « À vérifier ».")

    # ------------------------------------------------------------ export
    def export(self):
        if self.batch.running:
            return self._busy_msg()
        if not self.project.photos:
            return
        sel = self._selected_ids()
        n_review = sum(1 for p in self.project.photos if p.review and not p.validated)
        dlg = ExportDialog(self.project.export, self.project.settings.crop.ratio, len(self.project.photos), len(sel),
                           n_review, self)
        if dlg.exec() != ExportDialog.Accepted:
            return
        es = dlg.result_settings()
        self.project.export = es
        scope = dlg.scope()
        if scope == "selection":
            items = [self.project.by_id(i) for i in sel]
        elif scope == "ok":
            items = [p for p in self.project.photos if not (p.review and not p.validated)]
        else:
            items = list(self.project.photos)
        items = [i for i in items if i is not None and Path(i.path).exists()]
        unprepared = [i for i in items if not i.prepared]
        if unprepared:
            QMessageBox.information(self, "Photos non traitées",
                                    f"{len(unprepared)} photo(s) n'ont pas encore été traitées : "
                                    "cliquez d'abord sur « Traiter ».")
            items = [i for i in items if i.prepared]
            if not items:
                return
        try:
            from ..export.exporter import check_output_dir

            check_output_dir(es.output_dir, [i.path for i in items])
        except Exception as exc:
            QMessageBox.warning(self, "Exportation impossible", str(exc))
            return
        self.batch.export(self._snapshots(items), self._settings_copy(), es)
        self._set_running(True)
        self.mark_dirty()

    def sheets(self):
        if self.batch.running:
            return self._busy_msg()
        sel = self._selected_ids()
        ready = [p for p in self.project.photos if p.prepared]
        if not ready:
            QMessageBox.information(self, "Planches", "Traitez d'abord les photos.")
            return
        dlg = SheetsDialog(len([i for i in sel if self.project.by_id(i) and self.project.by_id(i).prepared]),
                           len(ready), self)
        if dlg.exec() != SheetsDialog.Accepted:
            return
        kind = dlg.kind()
        f, _ = QFileDialog.getSaveFileName(self, "Enregistrer les planches",
                                           str(Path(self.project.export.output_dir or Path.home()) /
                                               ("planche-contact.pdf" if kind == "contact" else "planches.pdf")),
                                           "PDF (*.pdf)")
        if not f:
            return
        items = ready if kind == "contact" else [self.project.by_id(i) for i in sel if self.project.by_id(i)
                                                 and self.project.by_id(i).prepared]
        self.batch.sheets(self._snapshots(items), self._settings_copy(), kind, dlg.layout_combo.currentData(), f,
                          dlg.title.text() or self.project.name)
        self._set_running(True)

    # ------------------------------------------------------------ divers
    def set_workers(self):
        n, ok = QInputDialog.getInt(self, "Traitements simultanés",
                                    "Nombre de photos traitées en parallèle\n(réduire si l'ordinateur manque de mémoire) :",
                                    self.batch.workers, 1, 16)
        if ok:
            self.batch.workers = n
            self.prefs["workers"] = n
            save_prefs(self.prefs)

    def toggle_theme(self):
        self.theme = "clair" if self.theme == "sombre" else "sombre"
        self.prefs["theme"] = self.theme
        save_prefs(self.prefs)
        self.c = apply_theme(QApplication.instance(), self.theme)
        self.c.update(colors(self.theme))
        self.gallery.itemDelegate().colors = self.c
        self.viewer.bg_color = self._qcolor(self.c["viewer"])
        self.theme_btn.setIcon(icon("sun" if self.theme == "sombre" else "moon", self.c["text"]))
        self.adv_btn.setIcon(icon("settings", self.c["text"]))
        for a in self.findChildren(QAction):
            name = a.property("icon_name")
            if name:
                a.setIcon(icon(name, self.c["text"]))
        self.viewer.update()
        self.gallery.viewport().update()

    def clear_project_cache(self):
        if self.batch.running:
            return self._busy_msg()
        if QMessageBox.question(self, "Données temporaires",
                                "Supprimer les miniatures, masques et aperçus de ce projet ?\n"
                                "Les photos devront être traitées à nouveau. Les originaux ne sont pas touchés.") \
                != QMessageBox.Yes:
            return
        self.project.clear_cache()
        self.preview.invalidate()
        self._load_project(self.project)
        self.mark_dirty()

    def clear_all_cache(self):
        if self.batch.running:
            return self._busy_msg()
        if QMessageBox.question(self, "Données temporaires",
                                "Supprimer TOUTES les données temporaires (tous projets) ?\n"
                                "Les originaux et les photos exportées ne sont pas touchés.") != QMessageBox.Yes:
            return
        n = clear_all_temporary_data()
        self.project.clear_cache()
        self._load_project(self.project)
        self.mark_dirty()
        self.status_label.setText(f"{n / 1e6:.1f} Mo de données temporaires supprimés.")

    def show_data_info(self):
        from ..utils.paths import cache_dir, user_data_dir

        QMessageBox.information(self, "Vos données", (
            "Toutes les données restent sur cet ordinateur. Aucune donnée n'est envoyée sur Internet.\n\n"
            f"Projets, styles et fonds personnalisés :\n{user_data_dir()}\n\n"
            f"Données temporaires (miniatures, masques) :\n{cache_dir()}\n\n"
            "Les données temporaires peuvent être supprimées à tout moment depuis ce menu."))

    def show_help(self):
        QMessageBox.information(self, "Guide rapide", (
            "1. Importez vos photos (bouton « Photos » ou glisser-déposer).\n"
            "2. Choisissez un style.\n"
            "3. Choisissez un fond.\n"
            "4. Cliquez sur « Traiter les photos ».\n"
            "5. Vérifiez les photos signalées « À vérifier » (filtre en haut de la galerie).\n"
            "6. Cliquez sur « Exporter ».\n\n"
            "Comparer avant/après : faites glisser le séparateur dans l'image.\n"
            "Zoom : molette de la souris ; double-clic : taille réelle / ajuster.\n"
            "Le mode avancé donne accès aux réglages fins, au pinceau de masque et au cadrage manuel."))

    def show_about(self):
        notices = ""
        for cand in (resource_path("THIRD_PARTY_NOTICES.md"), Path(__file__).resolve().parents[2] / "THIRD_PARTY_NOTICES.md"):
            if cand.exists():
                notices = cand.read_text(encoding="utf-8")
                break
        AboutDialog(__version__, notices, self).exec()

    def _warn_no_model(self):
        self.status_label.setText("Modèle IA de détourage absent : seul le détourage fond vert/bleu est disponible.")

    def closeEvent(self, ev):
        if self.batch.running:
            if QMessageBox.question(self, "Quitter", "Un traitement est en cours. Quitter quand même ?\n"
                                    "(Le projet pourra être repris plus tard.)") != QMessageBox.Yes:
                ev.ignore()
                return
            self.batch.cancel()
        self._dirty = True
        self.save_project_silent()
        self.preview_timer.stop()
        self.autosave.stop()
        self.preview.stop()
        self.model.pool.clear()
        self.model.pool.waitForDone(5000)
        if self.batch._thread is not None:
            self.batch._thread.join(10)
        ev.accept()

