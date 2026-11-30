"""Boîtes de dialogue : exportation, planches, à propos."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
)

from ..crop.framing import PRINT_SIZES_CM, RATIOS
from ..export.exporter import FORMATS, ExportSettings
from ..export.sheets import LAYOUTS
from .widgets import LabeledSlider, muted


class ExportDialog(QDialog):
    def __init__(self, es: ExportSettings, ratio_key: str, n_all: int, n_sel: int, n_review: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Exporter les photos")
        self.setMinimumWidth(520)
        self.es = ExportSettings.from_dict(es.to_dict())
        v = QVBoxLayout(self)

        g = QGroupBox("Photos à exporter")
        gl = QVBoxLayout(g)
        self.r_all = QRadioButton(f"Toutes les photos ({n_all})")
        self.r_sel = QRadioButton(f"Photos sélectionnées ({n_sel})")
        self.r_ok = QRadioButton(f"Toutes sauf celles « À vérifier » ({n_all - n_review})")
        self.r_all.setChecked(True)
        self.r_sel.setEnabled(n_sel > 0)
        for r in (self.r_all, self.r_sel, self.r_ok):
            gl.addWidget(r)
        v.addWidget(g)

        g = QGroupBox("Dossier de destination")
        gl = QHBoxLayout(g)
        self.dir_edit = QLineEdit(self.es.output_dir)
        self.dir_edit.setPlaceholderText("Choisissez un dossier distinct des originaux…")
        b = QPushButton("Parcourir…")
        b.clicked.connect(self._browse)
        gl.addWidget(self.dir_edit)
        gl.addWidget(b)
        v.addWidget(g)

        g = QGroupBox("Format")
        f = QFormLayout(g)
        self.fmt = QComboBox()
        for k, (lab, _e) in FORMATS.items():
            self.fmt.addItem(lab, k)
        self.fmt.setCurrentIndex(max(0, self.fmt.findData(self.es.format)))
        self.fmt.setToolTip("JPEG : fichiers légers pour l'impression et le partage.\n"
                            "PNG transparent : uniquement le sujet détouré (pour montages).\n"
                            "TIFF : sans perte, fichiers volumineux.")
        f.addRow("Type de fichier", self.fmt)
        self.quality = LabeledSlider("Qualité JPEG / WebP", 60, 100, self.es.quality, 1,
                                     "92 = excellente qualité. 100 = maximale (fichiers lourds).", fmt="{:.0f}")
        f.addRow(self.quality)
        self.size = QComboBox()
        self.size.addItem("Résolution d'origine (recommandé)", "original")
        self.size.addItem("Limiter le plus grand côté", "long_edge")
        pr = RATIOS.get(ratio_key, ("", None))[0]
        self.size.addItem(f"Format d'impression ({pr})" if ratio_key in PRINT_SIZES_CM
                          else "Format d'impression (choisir un format de tirage au cadrage)", "print")
        if ratio_key not in PRINT_SIZES_CM:
            self.size.model().item(2).setEnabled(False)
        self.size.setCurrentIndex(max(0, self.size.findData(self.es.resize_mode)))
        f.addRow("Taille", self.size)
        self.long_edge = QSpinBox()
        self.long_edge.setRange(400, 12000)
        self.long_edge.setSingleStep(100)
        self.long_edge.setSuffix(" px")
        self.long_edge.setValue(self.es.long_edge)
        f.addRow("Plus grand côté", self.long_edge)
        self.dpi = QSpinBox()
        self.dpi.setRange(72, 1200)
        self.dpi.setSuffix(" DPI")
        self.dpi.setValue(self.es.dpi)
        self.dpi.setToolTip("Résolution d'impression enregistrée dans le fichier (300 DPI = standard des laboratoires).")
        f.addRow("Résolution d'impression", self.dpi)
        v.addWidget(g)

        g = QGroupBox("Noms de fichiers")
        f = QFormLayout(g)
        self.naming = QComboBox()
        self.naming.addItem("Conserver le nom d'origine", "original")
        self.naming.addItem("Renommer par lot", "pattern")
        self.naming.setCurrentIndex(max(0, self.naming.findData(self.es.naming)))
        f.addRow("Mode", self.naming)
        self.pattern = QLineEdit(self.es.pattern)
        self.pattern.setToolTip("Variables : {nom} = nom d'origine, {n} = numéro.\nExemple : CM1_{n:03d} → CM1_001, CM1_002…")
        f.addRow("Modèle", self.pattern)
        self.start = QSpinBox()
        self.start.setRange(0, 100000)
        self.start.setValue(self.es.start_number)
        f.addRow("Premier numéro", self.start)
        self.prefix = QLineEdit(self.es.prefix)
        self.suffix = QLineEdit(self.es.suffix)
        f.addRow("Préfixe", self.prefix)
        f.addRow("Suffixe", self.suffix)
        v.addWidget(g)

        g = QGroupBox("Métadonnées et confidentialité")
        gl = QVBoxLayout(g)
        self.keep_meta = QCheckBox("Conserver les métadonnées de l'appareil (date, réglages)")
        self.keep_meta.setChecked(self.es.keep_metadata)
        self.strip_gps = QCheckBox("Supprimer les coordonnées GPS (recommandé)")
        self.strip_gps.setChecked(self.es.strip_gps)
        gl.addWidget(self.keep_meta)
        gl.addWidget(self.strip_gps)
        gl.addWidget(muted("Profil couleur sRGB intégré. Les fichiers originaux ne sont jamais modifiés."))
        v.addWidget(g)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Exporter")
        bb.button(QDialogButtonBox.Cancel).setText("Annuler")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.naming.currentIndexChanged.connect(self._sync)
        self.size.currentIndexChanged.connect(self._sync)
        self.fmt.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self):
        pat = self.naming.currentData() == "pattern"
        self.pattern.setEnabled(pat)
        self.start.setEnabled(pat)
        self.long_edge.setEnabled(self.size.currentData() == "long_edge")
        self.quality.setEnabled(self.fmt.currentData() in ("jpeg", "webp"))

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier d'exportation", self.dir_edit.text() or str(Path.home()))
        if d:
            self.dir_edit.setText(d)

    def _accept(self):
        if not self.dir_edit.text().strip():
            self._browse()
            if not self.dir_edit.text().strip():
                return
        self.accept()

    def result_settings(self) -> ExportSettings:
        es = self.es
        es.output_dir = self.dir_edit.text().strip()
        es.format = self.fmt.currentData()
        es.quality = int(self.quality.value())
        es.resize_mode = self.size.currentData()
        es.long_edge = self.long_edge.value()
        es.dpi = self.dpi.value()
        es.naming = self.naming.currentData()
        es.pattern = self.pattern.text() or "{nom}"
        es.start_number = self.start.value()
        es.prefix = self.prefix.text()
        es.suffix = self.suffix.text()
        es.keep_metadata = self.keep_meta.isChecked()
        es.strip_gps = self.strip_gps.isChecked()
        return es

    def scope(self) -> str:
        if self.r_sel.isChecked():
            return "selection"
        if self.r_ok.isChecked():
            return "ok"
        return "all"


class SheetsDialog(QDialog):
    def __init__(self, n_sel: int, n_all: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Planches d'impression")
        v = QVBoxLayout(self)
        self.r_contact = QRadioButton(f"Planche-contact de tout le lot ({n_all} photos, PDF A4)")
        self.r_print = QRadioButton(f"Planches A4 de tirages pour les photos sélectionnées ({n_sel})")
        self.r_contact.setChecked(True)
        self.r_print.setEnabled(n_sel > 0)
        v.addWidget(self.r_contact)
        v.addWidget(self.r_print)
        f = QFormLayout()
        self.layout_combo = QComboBox()
        for k, (lab, _s, _n) in LAYOUTS.items():
            self.layout_combo.addItem(lab, k)
        f.addRow("Disposition", self.layout_combo)
        self.title = QLineEdit("")
        self.title.setPlaceholderText("Ex. : Classe de CE2 — 2026")
        f.addRow("Titre (planche-contact)", self.title)
        v.addLayout(f)
        v.addWidget(muted("Les planches sont enregistrées en PDF prêt à imprimer (A4, 300 DPI pour les tirages)."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Créer…")
        bb.button(QDialogButtonBox.Cancel).setText("Annuler")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def kind(self) -> str:
        return "contact" if self.r_contact.isChecked() else "print"


ABOUT_HTML = """
<h2>PhotoStudio École</h2>
<p>Retouche automatique de portraits scolaires, 100 % locale.</p>
<ul>
<li>Aucune connexion Internet, aucun compte, aucune télémétrie.</li>
<li>Les photographies ne quittent jamais cet ordinateur.</li>
<li>Les fichiers originaux ne sont jamais modifiés.</li>
<li>Aucune reconnaissance faciale : la détection de visages sert uniquement au cadrage.</li>
</ul>
<p>Logiciel libre sous licence MIT. Composants tiers : Qt / PySide6 (LGPL-3.0), OpenCV (Apache-2.0),
NumPy (BSD-3), Pillow (MIT-CMU), ONNX Runtime (MIT), MODNet (Apache-2.0), YuNet (MIT),
libheif / libde265 via pi-heif (LGPL-3.0). Détails dans THIRD_PARTY_NOTICES.</p>
"""


def _credits_html() -> str:
    """Crédits des fonds photographiques et des photos de démonstration."""
    import json

    from ..utils.paths import resource_path

    parts = []
    for sub, key, title in (("backgrounds", "fonds", "Fonds photographiques"),
                            ("demo", "photos", "Photos de démonstration")):
        try:
            items = json.loads((resource_path(sub) / "CREDITS.json").read_text(encoding="utf-8"))[key]
        except Exception:
            continue
        rows = "".join(f"<li>{i.get('nom') or i.get('fichier')} — {i.get('auteur', '?')} — {i.get('licence', '?')}"
                       f"<br><small>{i.get('source', '')}</small></li>" for i in items)
        parts.append(f"<h3>{title}</h3><ul>{rows}</ul>")
    return "".join(parts)


class AboutDialog(QDialog):
    def __init__(self, version: str, notices: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("À propos de PhotoStudio École")
        self.resize(560, 520)
        v = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(False)
        html = ABOUT_HTML.replace("<h2>PhotoStudio École</h2>", f"<h2>PhotoStudio École {version}</h2>")
        html += _credits_html()
        if notices:
            html += "<hr><pre style='font-size:10px'>" + notices.replace("<", "&lt;") + "</pre>"
        tb.setHtml(html)
        v.addWidget(tb)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.button(QDialogButtonBox.Close).setText("Fermer")
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)

