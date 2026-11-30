"""Petits composants réutilisables."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QSlider, QWidget


class LabeledSlider(QWidget):
    """Curseur avec libellé, valeur affichée, infobulle pédagogique.
    Double-clic sur le libellé : retour à la valeur par défaut."""
    valueChanged = Signal(float)

    def __init__(self, label: str, vmin: float, vmax: float, value: float = 0.0, step: float = 0.01,
                 tooltip: str = "", fmt: str = "{:+.2f}", default: float | None = None, parent=None):
        super().__init__(parent)
        self.vmin, self.vmax, self.step, self.fmt = vmin, vmax, step, fmt
        self.default = value if default is None else default
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setHorizontalSpacing(8)
        lay.setVerticalSpacing(0)
        self.label = QLabel(label)
        self.value_label = QLabel()
        self.value_label.setObjectName("muted")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(round((vmax - vmin) / step)))
        lay.addWidget(self.label, 0, 0)
        lay.addWidget(self.value_label, 0, 1)
        lay.addWidget(self.slider, 1, 0, 1, 2)
        if tooltip:
            tip = tooltip + "\n\n(Double-cliquez sur le nom pour revenir à la valeur par défaut.)"
            for w in (self, self.label, self.slider):
                w.setToolTip(tip)
        self.slider.valueChanged.connect(self._changed)
        self.label.mouseDoubleClickEvent = lambda _e: self.setValue(self.default, emit=True)
        self.setValue(value)

    def _to_slider(self, v: float) -> int:
        return int(round((min(max(v, self.vmin), self.vmax) - self.vmin) / self.step))

    def value(self) -> float:
        return self.vmin + self.slider.value() * self.step

    def setValue(self, v: float, emit: bool = False) -> None:
        self.slider.blockSignals(not emit)
        self.slider.setValue(self._to_slider(float(v)))
        self.slider.blockSignals(False)
        self._update_label()
        if emit:
            self.valueChanged.emit(self.value())

    def _update_label(self):
        try:
            self.value_label.setText(self.fmt.format(self.value()))
        except Exception:
            self.value_label.setText(f"{self.value():.2f}")

    def _changed(self, _v):
        self._update_label()
        self.valueChanged.emit(self.value())


def step_label(num: int, text: str) -> QLabel:
    lab = QLabel(f"{num}. {text}")
    lab.setObjectName("step")
    return lab


def muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab
