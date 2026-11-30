"""Visionneuse : zoom, déplacement, comparaison avant/après à séparateur
déplaçable, affichage du masque et pinceaux de retouche du masque."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class ImageViewer(QWidget):
    strokeFinished = Signal(str, list, float)  # mode, points normalisés, rayon normalisé
    colorPicked = Signal(float, float)  # coordonnées normalisées

    MODE_AFTER, MODE_BEFORE, MODE_SPLIT, MODE_MASK = range(4)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.after: QImage | None = None
        self.before: QImage | None = None
        self.mask: QImage | None = None
        self.mode = self.MODE_SPLIT
        self.split = 0.5
        self.zoom = 1.0  # 1.0 = ajusté à la fenêtre
        self.center = QPointF(0.5, 0.5)  # centre de la vue en coordonnées normalisées
        self.tool: str | None = None  # None, "keep", "erase", "picker"
        self.brush = 0.03
        self._drag = None
        self._stroke: list = []
        self._hover: QPointF | None = None
        self.message = "Importez des photos pour commencer"
        self.busy = False
        self.bg_color = QColor("#161719")
        self.text_color = QColor("#9aa0a6")

    # --- données
    def set_images(self, after: QImage | None, before: QImage | None = None, mask: QImage | None = None,
                   keep_view: bool = True) -> None:
        size_changed = (self.after is None or after is None or after.size() != self.after.size())
        self.after, self.before, self.mask = after, before, mask
        if size_changed and not keep_view:
            self.fit()
        self.update()

    def set_message(self, text: str) -> None:
        self.message = text
        self.update()

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.update()

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        self.update()

    def set_tool(self, tool: str | None) -> None:
        self.tool = tool
        self.setCursor(Qt.CrossCursor if tool else Qt.ArrowCursor)
        self.update()

    def fit(self) -> None:
        self.zoom = 1.0
        self.center = QPointF(0.5, 0.5)
        self.update()

    def zoom_100(self) -> None:
        if not self.after:
            return
        fit = self._fit_scale()
        self.zoom = 1.0 / max(fit, 1e-6) if fit > 0 else 1.0
        self.update()

    # --- géométrie
    def _img(self) -> QImage | None:
        return self.after or self.before

    def _fit_scale(self) -> float:
        im = self._img()
        if not im or im.width() == 0:
            return 1.0
        return min((self.width() - 16) / im.width(), (self.height() - 16) / im.height())

    def _rect(self) -> QRectF:
        im = self._img()
        if not im:
            return QRectF()
        s = self._fit_scale() * self.zoom
        w, h = im.width() * s, im.height() * s
        x = self.width() / 2 - self.center.x() * w
        y = self.height() / 2 - self.center.y() * h
        return QRectF(x, y, w, h)

    def _to_norm(self, pos) -> QPointF:
        r = self._rect()
        if r.width() <= 0:
            return QPointF(0, 0)
        return QPointF((pos.x() - r.x()) / r.width(), (pos.y() - r.y()) / r.height())

    # --- dessin
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), self.bg_color)
        im = self._img()
        if not im:
            p.setPen(self.text_color)
            f = QFont(self.font())
            f.setPointSize(f.pointSize() + 3)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom * self._fit_scale() < 2)
        r = self._rect()
        if self.mode == self.MODE_SPLIT and self.before is not None and self.after is not None:
            sx = r.x() + r.width() * self.split
            p.save()
            p.setClipRect(QRectF(r.x(), r.y(), sx - r.x(), r.height()))
            p.drawImage(r, self.before)
            p.restore()
            p.save()
            p.setClipRect(QRectF(sx, r.y(), r.right() - sx, r.height()))
            p.drawImage(r, self.after)
            p.restore()
            p.setPen(QPen(QColor(255, 255, 255, 230), 2))
            p.drawLine(QPointF(sx, max(0, r.top())), QPointF(sx, min(self.height(), r.bottom())))
            cy = min(max(r.center().y(), 30), self.height() - 30)
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawEllipse(QPointF(sx, cy), 13, 13)
            p.setPen(QPen(QColor(40, 40, 40), 2))
            p.drawLine(QPointF(sx - 6, cy), QPointF(sx - 2, cy - 4))
            p.drawLine(QPointF(sx - 6, cy), QPointF(sx - 2, cy + 4))
            p.drawLine(QPointF(sx + 6, cy), QPointF(sx + 2, cy - 4))
            p.drawLine(QPointF(sx + 6, cy), QPointF(sx + 2, cy + 4))
            self._label(p, r.x() + 8, r.y() + 8, "Avant")
            self._label(p, r.right() - 60, r.y() + 8, "Après")
        elif self.mode == self.MODE_BEFORE and self.before is not None:
            p.drawImage(r, self.before)
            self._label(p, r.x() + 8, r.y() + 8, "Avant")
        elif self.mode == self.MODE_MASK and self.mask is not None:
            p.drawImage(r, self.before if self.before is not None else self.after)
            p.setOpacity(0.55)
            p.drawImage(r, self.mask)
            p.setOpacity(1.0)
            self._label(p, r.x() + 8, r.y() + 8, "Masque (rouge = fond retiré)")
        else:
            p.drawImage(r, self.after if self.after is not None else self.before)
        # pinceau
        if self.tool in ("keep", "erase") and self._hover is not None:
            rad = self.brush * max(r.width(), r.height())
            col = QColor(34, 197, 94) if self.tool == "keep" else QColor(239, 68, 68)
            p.setPen(QPen(col, 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self._hover, rad, rad)
            if len(self._stroke) > 1:
                path = QPainterPath()
                pts = [QPointF(r.x() + x * r.width(), r.y() + y * r.height()) for x, y in self._stroke]
                path.moveTo(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                c2 = QColor(col)
                c2.setAlpha(110)
                p.setPen(QPen(c2, rad * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPath(path)
        if self.busy:
            self._label(p, self.width() - 140, self.height() - 34, "Calcul en cours…")

    def _label(self, p: QPainter, x, y, text):
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 14
        p.save()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(QRectF(x, y, w, fm.height() + 8), 6, 6)
        p.setPen(QColor(255, 255, 255))
        p.drawText(QRectF(x, y, w, fm.height() + 8), Qt.AlignCenter, text)
        p.restore()

    # --- interactions
    def wheelEvent(self, ev):
        if not self._img():
            return
        before = self._to_norm(ev.position())
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self.zoom = float(min(max(self.zoom * factor, 0.2), 40.0))
        after = self._to_norm(ev.position())
        self.center = QPointF(self.center.x() + before.x() - after.x(), self.center.y() + before.y() - after.y())
        self.update()

    def _near_split(self, pos) -> bool:
        if self.mode != self.MODE_SPLIT or self.before is None:
            return False
        r = self._rect()
        return abs(pos.x() - (r.x() + r.width() * self.split)) < 14

    def mousePressEvent(self, ev):
        if not self._img():
            return
        pos = ev.position()
        if ev.button() == Qt.LeftButton and self.tool == "picker":
            n = self._to_norm(pos)
            if 0 <= n.x() <= 1 and 0 <= n.y() <= 1:
                self.colorPicked.emit(n.x(), n.y())
            return
        if ev.button() == Qt.LeftButton and self.tool in ("keep", "erase"):
            n = self._to_norm(pos)
            self._stroke = [(n.x(), n.y())]
            self.update()
            return
        if ev.button() == Qt.LeftButton and self._near_split(pos):
            self._drag = ("split", pos)
        else:
            self._drag = ("pan", pos, QPointF(self.center))
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        self._hover = pos
        if self.tool in ("keep", "erase") and self._stroke and ev.buttons() & Qt.LeftButton:
            n = self._to_norm(pos)
            lx, ly = self._stroke[-1]
            if abs(n.x() - lx) + abs(n.y() - ly) > 0.002:
                self._stroke.append((n.x(), n.y()))
            self.update()
            return
        if self._drag:
            if self._drag[0] == "split":
                r = self._rect()
                self.split = float(min(max((pos.x() - r.x()) / max(r.width(), 1), 0.0), 1.0))
            else:
                _, start, c0 = self._drag
                r = self._rect()
                self.center = QPointF(c0.x() - (pos.x() - start.x()) / max(r.width(), 1),
                                      c0.y() - (pos.y() - start.y()) / max(r.height(), 1))
            self.update()
        elif not self.tool:
            self.setCursor(Qt.SplitHCursor if self._near_split(pos) else Qt.ArrowCursor)
        if self.tool:
            self.update()

    def mouseReleaseEvent(self, ev):
        if self.tool in ("keep", "erase") and self._stroke:
            pts = [list(p) for p in self._stroke]
            self._stroke = []
            self.strokeFinished.emit(self.tool, pts, float(self.brush))
            self.update()
            return
        self._drag = None
        if not self.tool:
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, _ev):
        if self.zoom == 1.0:
            self.zoom_100()
        else:
            self.fit()

    def leaveEvent(self, _ev):
        self._hover = None
        self.update()
