"""Panneau de réglages (droite) : mode simple par étapes + onglets avancés."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..background.library import CATEGORIES, BackgroundLibrary, BackgroundSpec, render_spec
from ..core.pipeline import Adjustments
from ..crop.framing import CROP_MODES, RATIOS, CropAdjust
from ..export.exporter import to_uint8
from ..matting.engine import MATTING_MODES
from ..presets.builtin import PresetManager
from ..presets.model import LOOKS, PresetParams
from ..project.model import PhotoItem, Project
from ..render import PhotoEdits
from .icons import icon
from .widgets import LabeledSlider, muted, step_label


def _scroll(widget: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(widget)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return sa


def bg_icon(spec: BackgroundSpec, w: int = 64, h: int = 80) -> QIcon:
    if spec.kind == "original":
        img = np.full((h, w, 3), 0.25, np.float32)
        img[:, : w // 2] = (0.05, 0.35, 0.08)
    elif spec.kind == "transparent":
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.where(((yy // 8 + xx // 8) % 2 == 0)[..., None], 0.8, 0.45).astype(np.float32) * np.ones(3, np.float32)
    elif spec.kind == "image" and spec.path:
        try:
            from ..background.library import render_background

            img = render_background(spec, w, h)
        except Exception:
            img = np.full((h, w, 3), 0.3, np.float32)
    else:
        img = render_spec(spec, w * 2, h * 2)[::2, ::2]
    u8 = np.ascontiguousarray(to_uint8(img))
    qi = QImage(u8.data, u8.shape[1], u8.shape[0], u8.strides[0], QImage.Format_RGB888).copy()
    return QIcon(QPixmap.fromImage(qi))


class SettingsPanel(QWidget):
    addPhotos = Signal()
    loadDemo = Signal()
    addFolder = Signal(bool)
    processRequested = Signal()
    exportRequested = Signal()
    sheetsRequested = Signal()
    globalChanged = Signal()
    editsChanged = Signal()
    toolChanged = Signal(object)
    applyToSelection = Signal()
    applyToAll = Signal()
    resetEdits = Signal()
    clearStrokes = Signal()
    importBackground = Signal()
    pickerRequested = Signal()
    savePreset = Signal()
    importPreset = Signal()
    exportPreset = Signal()
    copyStyle = Signal()
    validatePhoto = Signal()
    brushSizeChanged = Signal(float)

    def __init__(self, presets: PresetManager, backgrounds: BackgroundLibrary, parent=None):
        super().__init__(parent)
        self.presets = presets
        self.backgrounds = backgrounds
        self.project: Project | None = None
        self.item: PhotoItem | None = None
        self._loading = False
        self.setMinimumWidth(370)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setExpanding(False)
        self.tabs.tabBar().setElideMode(Qt.ElideNone)
        lay.addWidget(self.tabs)
        self.tabs.addTab(_scroll(self._build_simple()), "Essentiel")
        self.adv_tabs = [
            (_scroll(self._build_photo_tab()), "Photo"),
            (_scroll(self._build_style_tab()), "Style"),
            (_scroll(self._build_matting_tab()), "Détourage"),
            (_scroll(self._build_bg_tab()), "Fond"),
            (_scroll(self._build_crop_tab()), "Cadrage"),
        ]
        self.set_advanced(False)

    # ------------------------------------------------------------------ simple
    def _build_simple(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(10)
        v.addWidget(step_label(1, "Importer les photos"))
        row = QHBoxLayout()
        b1 = QPushButton(icon("add_photo", "#3b82f6"), " Photos…")
        b1.setToolTip("Choisir une ou plusieurs photos (JPEG, PNG, TIFF, WebP, HEIC).\n"
                      "Vous pouvez aussi glisser-déposer des fichiers ou des dossiers dans la fenêtre.")
        b2 = QPushButton(icon("folder", "#3b82f6"), " Dossier…")
        b2.setToolTip("Importer toutes les photos d'un dossier.")
        b1.clicked.connect(self.addPhotos)
        self.recursive = QCheckBox("Inclure les sous-dossiers")
        self.recursive.setToolTip("Importer aussi les photos des dossiers contenus dans le dossier choisi.")
        b2.clicked.connect(lambda: self.addFolder.emit(self.recursive.isChecked()))
        row.addWidget(b1)
        row.addWidget(b2)
        v.addLayout(row)
        v.addWidget(self.recursive)
        self.demo_btn = QPushButton("Charger les photos de démonstration")
        self.demo_btn.setToolTip("Ajoute quelques portraits libres de droits (dont des photos sur fond vert)\n"
                                 "pour découvrir l'application sans utiliser de photos d'élèves.")
        self.demo_btn.clicked.connect(self.loadDemo)
        v.addWidget(self.demo_btn)
        self.count_label = muted("Aucune photo.")
        v.addWidget(self.count_label)

        v.addWidget(step_label(2, "Choisir un style"))
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("Le style définit le rendu photographique. Chaque photo est analysée\n"
                                     "individuellement : les corrections s'adaptent à son exposition et à ses couleurs.")
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        v.addWidget(self.preset_combo)
        self.preset_desc = muted("")
        v.addWidget(self.preset_desc)
        self.intensity = LabeledSlider("Intensité", 0, 100, 100, 1, "Force globale des corrections (0 % = photo d'origine).",
                                       fmt="{:.0f} %", default=100)
        self.intensity.valueChanged.connect(self._on_global)
        v.addWidget(self.intensity)

        v.addWidget(step_label(3, "Choisir un fond"))
        self.session_type = QComboBox()
        self.session_type.addItem("Photos devant un vrai décor : garder le fond", "decor")
        self.session_type.addItem("Fond vert ou fond à remplacer", "replace")
        self.session_type.setToolTip(
            "Décor réel (toile décorée, accessoires de Noël…) : le fond est conservé, l'enfant est\n"
            "retouché dans son décor et cadré en plan large.\n"
            "Fond vert : l'enfant est détouré et placé sur le fond choisi ci-dessous.")
        self.session_type.currentIndexChanged.connect(self._on_session_type)
        v.addWidget(self.session_type)
        self.decor_hint = muted("Le décor de la photo est conservé. Cadrage conseillé : « Scène entière ».")
        v.addWidget(self.decor_hint)
        self.bg_cat = QComboBox()
        self.bg_cat.addItems(["Tous"] + CATEGORIES)
        self.bg_cat.currentIndexChanged.connect(self._fill_backgrounds)
        v.addWidget(self.bg_cat)
        self.bg_list = QListWidget()
        self.bg_list.setViewMode(QListWidget.IconMode)
        self.bg_list.setIconSize(QSize(64, 80))
        self.bg_list.setGridSize(QSize(84, 112))
        self.bg_list.setResizeMode(QListWidget.Adjust)
        self.bg_list.setMovement(QListWidget.Static)
        self.bg_list.setWordWrap(True)
        self.bg_list.setMinimumHeight(250)
        self.bg_list.setToolTip("Le fond remplace l'arrière-plan d'origine (fond vert, bleu ou décor ordinaire).\n"
                                "« Fond d'origine » conserve l'arrière-plan.")
        self.bg_list.currentItemChanged.connect(self._on_bg)
        v.addWidget(self.bg_list)
        bimp = QPushButton("Importer un fond personnalisé…")
        bimp.clicked.connect(self.importBackground)
        v.addWidget(bimp)

        v.addWidget(step_label(4, "Cadrage"))
        f = QFormLayout()
        self.crop_mode = QComboBox()
        for k, lab in CROP_MODES.items():
            self.crop_mode.addItem(lab, k)
        self.crop_mode.setToolTip("Le cadrage utilise la position des visages (sans aucune reconnaissance des personnes).\n"
                                  "La tête n'est jamais coupée ; les photos de groupe gardent tout le monde.")
        self.crop_ratio = QComboBox()
        for k, (lab, _r) in RATIOS.items():
            self.crop_ratio.addItem(lab, k)
        self.crop_mode.currentIndexChanged.connect(self._on_global)
        self.crop_ratio.currentIndexChanged.connect(self._on_global)
        f.addRow("Type", self.crop_mode)
        f.addRow("Format", self.crop_ratio)
        v.addLayout(f)

        v.addSpacing(6)
        self.process_btn = QPushButton(icon("play", "#ffffff"), "  Traiter les photos")
        self.process_btn.setObjectName("primary")
        self.process_btn.setToolTip("Analyse, détourage, retouche et contrôle qualité de toutes les photos.\n"
                                    "Les fichiers originaux ne sont jamais modifiés.")
        self.process_btn.clicked.connect(self.processRequested)
        v.addWidget(self.process_btn)
        self.export_btn = QPushButton(icon("export", "#ffffff"), "  Exporter")
        self.export_btn.setObjectName("success")
        self.export_btn.setToolTip("Enregistrer les photos finales en pleine résolution dans un dossier séparé.")
        self.export_btn.clicked.connect(self.exportRequested)
        v.addWidget(self.export_btn)
        sh = QPushButton(icon("sheet", "#3b82f6"), " Planches d'impression…")
        sh.setToolTip("Créer des planches A4 imprimables ou une planche-contact (PDF) du lot.")
        sh.clicked.connect(self.sheetsRequested)
        v.addWidget(sh)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ onglet photo
    def _build_photo_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.photo_title = QLabel("Aucune photo sélectionnée")
        self.photo_title.setObjectName("title")
        self.photo_title.setWordWrap(True)
        v.addWidget(self.photo_title)
        self.issues_label = muted("")
        v.addWidget(self.issues_label)
        self.validate_btn = QPushButton(icon("check", "#16a34a"), " Marquer comme vérifiée")
        self.validate_btn.setToolTip("Retire la photo de la catégorie « À vérifier ».")
        self.validate_btn.clicked.connect(self.validatePhoto)
        v.addWidget(self.validate_btn)
        g = QGroupBox("Réglages de cette photo")
        gl = QVBoxLayout(g)
        self.adj = {}
        specs = [
            ("exposure", "Exposition (IL)", -2, 2, 0.05, "Éclaircit ou assombrit la photo, en plus de la correction automatique."),
            ("temperature", "Température", -1, 1, 0.02, "Négatif : plus froid (bleu). Positif : plus chaud (orangé)."),
            ("tint", "Teinte", -1, 1, 0.02, "Négatif : plus vert. Positif : plus magenta."),
            ("contrast", "Contraste", -0.6, 0.6, 0.02, "Écart entre zones claires et sombres."),
            ("shadows", "Ombres", -0.5, 0.8, 0.02, "Déboucher (éclaircir) les zones sombres."),
            ("highlights", "Hautes lumières", -0.5, 0.8, 0.02, "Récupérer le détail des zones très claires."),
            ("vibrance", "Vibrance", -0.6, 0.6, 0.02, "Renforce les couleurs ternes en épargnant la peau."),
            ("saturation", "Saturation", -1, 0.5, 0.02, "Intensité de toutes les couleurs (-1 = noir et blanc)."),
            ("sharpen", "Netteté", -0.6, 1.0, 0.02, "Accentuation des détails (sans halo)."),
        ]
        for key, lab, a, b, st, tip in specs:
            s = LabeledSlider(lab, a, b, 0.0, st, tip, default=0.0)
            s.valueChanged.connect(self._on_edits)
            self.adj[key] = s
            gl.addWidget(s)
        v.addWidget(g)
        b1 = QPushButton("Appliquer ces réglages à la sélection")
        b1.setToolTip("Copie les réglages, le cadrage manuel et les options de détourage de cette photo\n"
                      "vers toutes les photos sélectionnées dans la galerie.")
        b2 = QPushButton("Appliquer ces réglages à tout le lot")
        b3 = QPushButton("Réinitialiser cette photo")
        b1.clicked.connect(self.applyToSelection)
        b2.clicked.connect(self.applyToAll)
        b3.clicked.connect(self.resetEdits)
        for b in (b1, b2, b3):
            v.addWidget(b)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ onglet style
    def _build_style_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(muted("Objectifs du style appliqués à tout le lot. Les valeurs sont adaptées "
                          "automatiquement à chaque photo."))
        self.pp = {}
        groups = [
            ("Exposition et couleurs", [
                ("auto_exposure", "Exposition automatique", 0, 1, 0.05, "Force de la correction d'exposition automatique."),
                ("exposure_bias", "Luminosité (IL)", -1, 1, 0.05, "Décalage d'exposition ajouté à toutes les photos."),
                ("auto_wb", "Balance des blancs auto", 0, 1, 0.05, "Force de la neutralisation des dominantes de couleur."),
                ("warmth", "Chaleur", -0.6, 0.6, 0.02, "Température de couleur du style."),
                ("tint", "Teinte", -0.5, 0.5, 0.02, "Vert ↔ magenta."),
                ("vibrance", "Vibrance", -0.5, 0.5, 0.02, "Couleurs ternes renforcées, peau épargnée."),
                ("saturation", "Saturation", -1, 0.4, 0.02, "Intensité globale des couleurs."),
                ("skin_protect", "Protection des tons chair", 0, 1, 0.05, "Empêche les réglages de couleur de modifier la carnation."),
            ]),
            ("Tonalité", [
                ("contrast", "Contraste", -0.5, 0.6, 0.02, "Contraste de base."),
                ("target_contrast", "Contraste adaptatif visé", 0, 3, 0.05, "Contraste visé (0 = désactivé)."),
                ("shadows", "Ombres", 0, 1, 0.02, "Débouchage des ombres (selon le contenu de chaque photo)."),
                ("highlights", "Hautes lumières", 0, 1, 0.02, "Récupération des hautes lumières."),
                ("midtones", "Tons moyens", -0.6, 0.6, 0.02, "Éclaircit/assombrit les tons moyens."),
                ("auto_levels", "Niveaux automatiques", 0, 1, 0.05, "Ajuste noir et blanc selon l'histogramme."),
                ("fade", "Noirs délavés", 0, 1, 0.05, "Effet film (noirs relevés)."),
            ]),
            ("Détails et effets", [
                ("denoise", "Réduction du bruit", 0, 1, 0.05, "Adaptée au bruit mesuré sur chaque photo."),
                ("chroma_denoise", "Bruit de couleur", 0, 1, 0.05, "Supprime les taches de couleur dans les ombres."),
                ("sharpen", "Netteté", 0, 1.5, 0.05, "Accentuation adaptative, sans halo ni bruit accentué."),
                ("microcontrast", "Microcontraste", 0, 1, 0.05, "Relief des tons moyens (épargne la peau)."),
                ("vignette", "Vignettage", 0, 1, 0.05, "Assombrit légèrement les bords."),
                ("look_strength", "Force du rendu", 0, 1, 0.05, "Intensité du rendu (noir et blanc, vintage…)."),
                ("harmonize", "Harmonisation de la séance", 0, 1, 0.05,
                 "Uniformise luminosité et couleurs entre les photos d'une même séance."),
            ]),
        ]
        for title, items in groups:
            g = QGroupBox(title)
            gl = QVBoxLayout(g)
            for key, lab, a, b, st, tip in items:
                s = LabeledSlider(lab, a, b, 0.0, st, tip, fmt="{:.2f}")
                s.valueChanged.connect(self._on_preset_param)
                self.pp[key] = s
                gl.addWidget(s)
            if title == "Détails et effets":
                self.look_combo = QComboBox()
                for k, lab in LOOKS.items():
                    self.look_combo.addItem(lab, k)
                self.look_combo.currentIndexChanged.connect(self._on_preset_param)
                gl.addWidget(QLabel("Rendu"))
                gl.addWidget(self.look_combo)
            v.addWidget(g)
        row = QHBoxLayout()
        for text, sig in (("Enregistrer…", self.savePreset), ("Importer…", self.importPreset),
                          ("Exporter…", self.exportPreset)):
            b = QPushButton(text)
            b.clicked.connect(sig)
            row.addWidget(b)
        v.addLayout(row)
        cs = QPushButton("Copier le style d'une photo de référence…")
        cs.setToolTip("Analyse les tons et l'ambiance colorée d'une photo choisie et les applique au lot,\n"
                      "de façon mesurée (peau protégée, aucune déformation).")
        cs.clicked.connect(self.copyStyle)
        v.addWidget(cs)
        v.addStretch(1)
        return w

    # -------------------------------------------------------- onglet détourage
    def _build_matting_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.m_mode = QComboBox()
        for k, lab in MATTING_MODES.items():
            self.m_mode.addItem(lab, k)
        self.m_mode.setToolTip("Automatique : fond vert/bleu détecté → hybride (incrustation + IA) ;\n"
                               "autre fond → détourage intelligent par IA locale.")
        self.m_screen = QComboBox()
        for k, lab in (("auto", "Détection automatique"), ("green", "Fond vert"), ("blue", "Fond bleu")):
            self.m_screen.addItem(lab, k)
        self.m_mode.currentIndexChanged.connect(self._on_global)
        self.m_screen.currentIndexChanged.connect(self._on_global)
        f.addRow("Méthode", self.m_mode)
        f.addRow("Couleur du fond", self.m_screen)
        v.addLayout(f)
        pick = QPushButton(icon("picker", "#3b82f6"), " Pipette : cliquer sur le fond")
        pick.setToolTip("Cliquez ensuite dans la photo sur la couleur du fond vert ou bleu.")
        pick.clicked.connect(self.pickerRequested)
        v.addWidget(pick)
        self.m_tol = LabeledSlider("Tolérance", 0, 1, 0.5, 0.02, "Plus élevé : retire davantage de fond sur les contours.", fmt="{:.2f}")
        self.m_despill = LabeledSlider("Suppression des reflets", 0, 1, 1.0, 0.05,
                                       "Retire les reflets verts/bleus sur les cheveux et la peau.", fmt="{:.2f}")
        self.m_shift = LabeledSlider("Ajustement des contours", -1, 1, 0.0, 0.05,
                                     "Négatif : resserre le masque. Positif : l'élargit.", default=0.0)
        self.m_feather = LabeledSlider("Adoucissement des bords", 0, 1, 0.0, 0.05, "Bords plus doux.", fmt="{:.2f}")
        for s in (self.m_tol, self.m_despill, self.m_shift, self.m_feather):
            s.valueChanged.connect(self._on_global)
            v.addWidget(s)
        self.m_protect = QCheckBox("Protéger les vêtements de la couleur du fond")
        self.m_protect.setChecked(True)
        self.m_protect.stateChanged.connect(self._on_global)
        v.addWidget(self.m_protect)
        g = QGroupBox("Retouche manuelle du masque (photo affichée)")
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(False)
        self.keep_btn = QToolButton()
        self.keep_btn.setText("Conserver")
        self.keep_btn.setIcon(icon("brush_keep", "#22c55e"))
        self.keep_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.keep_btn.setCheckable(True)
        self.keep_btn.setToolTip("Peindre sur les zones du sujet effacées par erreur.")
        self.erase_btn = QToolButton()
        self.erase_btn.setText("Effacer")
        self.erase_btn.setIcon(icon("brush_erase", "#ef4444"))
        self.erase_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.erase_btn.setCheckable(True)
        self.erase_btn.setToolTip("Peindre sur les restes de fond à retirer.")
        self.keep_btn.toggled.connect(lambda c: self._tool("keep", c))
        self.erase_btn.toggled.connect(lambda c: self._tool("erase", c))
        row.addWidget(self.keep_btn)
        row.addWidget(self.erase_btn)
        gl.addLayout(row)
        self.brush = LabeledSlider("Taille du pinceau", 0.005, 0.12, 0.03, 0.005, "Taille relative du pinceau.", fmt="{:.3f}")
        self.brush.valueChanged.connect(self.brushSizeChanged)
        gl.addWidget(self.brush)
        clr = QPushButton("Effacer les retouches du masque")
        clr.clicked.connect(self.clearStrokes)
        gl.addWidget(clr)
        gl.addWidget(muted("Astuce : choisissez l'affichage « Masque » dans la barre d'outils pour visualiser le détourage."))
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tool(self, name: str, checked: bool):
        if checked:
            other = self.erase_btn if name == "keep" else self.keep_btn
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
            self.toolChanged.emit(name)
        elif not self.keep_btn.isChecked() and not self.erase_btn.isChecked():
            self.toolChanged.emit(None)

    def reset_tools(self):
        for b in (self.keep_btn, self.erase_btn):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)

    # ------------------------------------------------------------- onglet fond
    def _build_bg_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.b = {}
        for key, lab, a, b_, st, val, tip in [
            ("blur", "Flou du fond", 0, 1, 0.02, 0.0, "Floute l'arrière-plan (effet de profondeur)."),
            ("zoom", "Zoom", 1, 3, 0.05, 1.0, "Agrandit l'arrière-plan."),
            ("offset_x", "Position horizontale", -1, 1, 0.05, 0.0, "Décale l'arrière-plan."),
            ("offset_y", "Position verticale", -1, 1, 0.05, 0.0, "Décale l'arrière-plan."),
            ("brightness", "Luminosité du fond", -1, 1, 0.05, 0.0, "Éclaircit ou assombrit le fond seulement."),
            ("shadow", "Ombre douce", 0, 1, 0.05, 0.0, "Ombre portée légère du sujet sur le fond."),
            ("harmonize", "Harmonisation sujet / fond", 0, 1, 0.05, 0.35,
             "Rapproche légèrement les couleurs du sujet de l'ambiance du fond (peau épargnée)."),
            ("light_wrap", "Intégration des contours", 0, 1, 0.05, 0.25,
             "La lumière du fond enveloppe légèrement les contours du sujet."),
        ]:
            s = LabeledSlider(lab, a, b_, val, st, tip, fmt="{:.2f}", default=val)
            s.valueChanged.connect(self._on_global)
            self.b[key] = s
            v.addWidget(s)
        v.addStretch(1)
        return w

    # ---------------------------------------------------------- onglet cadrage
    def _build_crop_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.headroom = LabeledSlider("Marge au-dessus de la tête", 0.0, 0.25, 0.09, 0.01,
                                      "Espace entre le haut de la tête et le bord supérieur (en % de la hauteur).",
                                      fmt="{:.0%}", default=0.09)
        self.headroom.valueChanged.connect(self._on_global)
        v.addWidget(self.headroom)
        g = QGroupBox("Ajustement manuel (photo affichée)")
        gl = QVBoxLayout(g)
        self.c_dx = LabeledSlider("Décalage horizontal", -0.3, 0.3, 0.0, 0.01, "Déplace le cadre.", default=0.0)
        self.c_dy = LabeledSlider("Décalage vertical", -0.3, 0.3, 0.0, 0.01, "Déplace le cadre.", default=0.0)
        self.c_scale = LabeledSlider("Taille du cadre", 0.6, 1.6, 1.0, 0.02, "Agrandit ou réduit le cadre.",
                                     fmt="{:.2f}", default=1.0)
        for s in (self.c_dx, self.c_dy, self.c_scale):
            s.valueChanged.connect(self._on_edits)
            gl.addWidget(s)
        v.addWidget(g)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------- chargement
    def set_advanced(self, adv: bool) -> None:
        while self.tabs.count() > 1:
            self.tabs.removeTab(1)
        if adv:
            for wdg, title in self.adv_tabs:
                self.tabs.addTab(wdg, title)
        self.tabs.tabBar().setVisible(adv)

    def fill_presets(self) -> None:
        old = self._loading
        self._loading = True
        self.preset_combo.clear()
        for p in self.presets.all():
            self.preset_combo.addItem(p.name + ("" if p.builtin else " (perso)"), p.id)
            self.preset_combo.setItemData(self.preset_combo.count() - 1, p.description, Qt.ToolTipRole)
        if self.project:
            i = self.preset_combo.findData(self.project.preset_id)
            self.preset_combo.setCurrentIndex(max(0, i))
            self.preset_desc.setText(self.presets.get(self.project.preset_id).description)
        self._loading = old

    def _fill_backgrounds(self) -> None:
        cat = self.bg_cat.currentText()
        cur = self.project.settings.background.background_id if self.project else None
        old = self._loading
        self._loading = True
        self.bg_list.clear()
        sel = None
        for spec in self.backgrounds.all():
            if cat != "Tous" and spec.category != cat:
                continue
            it = QListWidgetItem(bg_icon(spec), spec.name)
            it.setData(Qt.UserRole, spec.id)
            it.setToolTip(f"{spec.name} — {spec.category}")
            self.bg_list.addItem(it)
            if spec.id == cur:
                sel = it
        if sel:
            self.bg_list.setCurrentItem(sel)
        self._loading = old

    def load_project(self, project: Project) -> None:
        self.project = project
        s = project.settings
        self._loading = True
        self.fill_presets()
        self._fill_backgrounds()
        decor = s.background.background_id == "original"
        self.session_type.setCurrentIndex(self.session_type.findData("decor" if decor else "replace"))
        self._sync_session_widgets(decor)
        self.intensity.setValue(s.intensity * 100)
        self.crop_mode.setCurrentIndex(max(0, self.crop_mode.findData(s.crop.mode)))
        self.crop_ratio.setCurrentIndex(max(0, self.crop_ratio.findData(s.crop.ratio)))
        self.headroom.setValue(s.crop.headroom)
        self.m_mode.setCurrentIndex(max(0, self.m_mode.findData(s.matting.mode)))
        self.m_screen.setCurrentIndex(max(0, self.m_screen.findData(s.matting.screen)))
        self.m_tol.setValue(s.matting.tolerance)
        self.m_despill.setValue(s.matting.despill)
        self.m_shift.setValue(s.matting.edge_shift)
        self.m_feather.setValue(s.matting.feather)
        self.m_protect.setChecked(s.matting.protect_clothes)
        for k, sl in self.b.items():
            sl.setValue(getattr(s.background, k))
        self._load_preset_params(s.preset)
        self._loading = False
        self.set_photo(None)

    def reload_preset_params(self) -> None:
        if self.project:
            self._load_preset_params(self.project.settings.preset)

    def _load_preset_params(self, pp: PresetParams) -> None:
        old = self._loading
        self._loading = True
        for k, sl in self.pp.items():
            sl.setValue(getattr(pp, k))
        self.look_combo.setCurrentIndex(max(0, self.look_combo.findData(pp.look)))
        self._loading = old

    def set_photo(self, item: PhotoItem | None) -> None:
        self.item = item
        self._loading = True
        if item is None:
            self.photo_title.setText("Aucune photo sélectionnée")
            self.issues_label.setText("")
            e = PhotoEdits()
        else:
            self.photo_title.setText(item.name)
            if item.error:
                self.issues_label.setText(f"Erreur : {item.error}")
            elif item.issues:
                self.issues_label.setText("\n".join("• " + i["message"] for i in item.issues))
            else:
                self.issues_label.setText("Aucun problème détecté." if item.status == "done" else "")
            e = item.get_edits()
        self.validate_btn.setEnabled(bool(item and item.review and not item.validated))
        for k, sl in self.adj.items():
            sl.setValue(getattr(e.adjustments, k))
        self.c_dx.setValue(e.crop_adjust.dx)
        self.c_dy.setValue(e.crop_adjust.dy)
        self.c_scale.setValue(e.crop_adjust.scale)
        self._loading = False

    def update_counts(self, n: int, review: int, errors: int, done: int) -> None:
        if n == 0:
            self.count_label.setText("Aucune photo. Glissez-déposez des photos ou un dossier dans la fenêtre.")
        else:
            t = f"{n} photo{'s' if n > 1 else ''} — {done} traitée{'s' if done > 1 else ''}"
            if review:
                t += f" — {review} à vérifier"
            if errors:
                t += f" — {errors} erreur{'s' if errors > 1 else ''}"
            self.count_label.setText(t)
        self.export_btn.setEnabled(n > 0)
        self.process_btn.setEnabled(n > 0)

    # ------------------------------------------------------------- événements
    def _on_preset(self, _i):
        if self._loading or not self.project:
            return
        pid = self.preset_combo.currentData()
        p = self.presets.get(pid)
        self.project.preset_id = p.id
        self.project.settings.preset = PresetParams.from_dict(p.params.to_dict())
        self.preset_desc.setText(p.description)
        self._load_preset_params(self.project.settings.preset)
        self.globalChanged.emit()

    def _sync_session_widgets(self, decor: bool) -> None:
        self.bg_cat.setVisible(not decor)
        self.bg_list.setVisible(not decor)
        self.decor_hint.setVisible(decor)

    def _on_session_type(self, _i):
        decor = self.session_type.currentData() == "decor"
        self._sync_session_widgets(decor)
        if self._loading or not self.project:
            return
        s = self.project.settings
        if decor:
            s.background.background_id = "original"
            s.background_spec = None
            s.crop.mode = "scene"
            self.crop_mode.setCurrentIndex(max(0, self.crop_mode.findData("scene")))
        else:
            if s.background.background_id == "original":
                s.background.background_id = "studio-gris"
            if s.crop.mode == "scene":
                s.crop.mode = "bust"
                self.crop_mode.setCurrentIndex(max(0, self.crop_mode.findData("bust")))
            self._fill_backgrounds()
        self.globalChanged.emit()

    def _on_bg(self, cur, _prev):
        if self._loading or not self.project or cur is None:
            return
        bid = cur.data(Qt.UserRole)
        spec = self.backgrounds.get(bid)
        self.project.settings.background.background_id = bid
        custom = spec.kind == "image" and spec.category == "Personnalisés"
        self.project.settings.background_spec = spec.to_dict() if custom else None
        self.globalChanged.emit()

    def select_background(self, bid: str) -> None:
        self.bg_cat.setCurrentIndex(0)
        self._fill_backgrounds()
        for i in range(self.bg_list.count()):
            if self.bg_list.item(i).data(Qt.UserRole) == bid:
                self.bg_list.setCurrentRow(i)
                break

    def _on_preset_param(self, *_):
        if self._loading or not self.project:
            return
        pp = self.project.settings.preset
        for k, sl in self.pp.items():
            setattr(pp, k, float(sl.value()))
        pp.look = self.look_combo.currentData() or "none"
        self.globalChanged.emit()

    def _on_global(self, *_):
        if self._loading or not self.project:
            return
        s = self.project.settings
        s.intensity = self.intensity.value() / 100.0
        s.crop.mode = self.crop_mode.currentData()
        s.crop.ratio = self.crop_ratio.currentData()
        s.crop.headroom = self.headroom.value()
        s.matting.mode = self.m_mode.currentData()
        s.matting.screen = self.m_screen.currentData()
        s.matting.tolerance = self.m_tol.value()
        s.matting.despill = self.m_despill.value()
        s.matting.edge_shift = self.m_shift.value()
        s.matting.feather = self.m_feather.value()
        s.matting.protect_clothes = self.m_protect.isChecked()
        for k, sl in self.b.items():
            setattr(s.background, k, float(sl.value()))
        self.globalChanged.emit()

    def set_screen(self, kind: str) -> None:
        self.m_screen.setCurrentIndex(max(0, self.m_screen.findData(kind)))

    def _on_edits(self, *_):
        if self._loading or not self.item:
            return
        e = self.item.get_edits()
        e.adjustments = Adjustments(**{k: float(sl.value()) for k, sl in self.adj.items()})
        e.crop_adjust = CropAdjust(self.c_dx.value(), self.c_dy.value(), self.c_scale.value())
        self.item.set_edits(e)
        self.editsChanged.emit()
