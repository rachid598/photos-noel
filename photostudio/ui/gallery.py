"""Galerie de miniatures (chargement asynchrone, filtrage, tri)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QRect,
    QRunnable,
    QSize,
    QSortFilterProxyModel,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QListView, QStyle, QStyledItemDelegate

from ..core.imageio import make_thumbnail
from ..project.model import STATUS_LABELS, PhotoItem

THUMB = 200
ROLE_ITEM = Qt.UserRole + 1
ROLE_SORT_DATE = Qt.UserRole + 2
ROLE_SORT_STATE = Qt.UserRole + 3


class _ThumbSignals(QObject):
    ready = Signal(str, QImage)


class ThumbJob(QRunnable):
    def __init__(self, pid: str, path: str, cache: Path, signals: _ThumbSignals):
        super().__init__()
        self.pid, self.path, self.cache, self.signals = pid, path, cache, signals

    def run(self):
        try:
            key = hashlib.sha1(f"{self.path}:{Path(self.path).stat().st_mtime}".encode()).hexdigest()[:16]
            tp = self.cache / f"{key}.jpg"
            if tp.exists():
                img = QImage(str(tp))
            else:
                pil = make_thumbnail(self.path, THUMB)
                self.cache.mkdir(parents=True, exist_ok=True)
                pil.save(tp, "JPEG", quality=82)
                img = QImage(str(tp))
        except Exception:
            img = QImage()
        self.signals.ready.emit(self.pid, img)


class PhotoListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[PhotoItem] = []
        self.thumbs: dict[str, QPixmap] = {}
        self.after: dict[str, QPixmap] = {}
        self.show_after = True
        self.cache_dir: Path | None = None
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(2)
        self.signals = _ThumbSignals()
        self.signals.ready.connect(self._on_thumb)
        self._requested: set[str] = set()

    def set_items(self, items: list[PhotoItem], cache_dir: Path) -> None:
        self.beginResetModel()
        self.items = items
        self.cache_dir = cache_dir
        self.thumbs.clear()
        self.after.clear()
        self._requested.clear()
        self.endResetModel()

    def refresh(self) -> None:
        self.beginResetModel()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.items):
            return None
        it = self.items[index.row()]
        if role == Qt.DisplayRole:
            return it.name
        if role == ROLE_ITEM:
            return it
        if role == ROLE_SORT_DATE:
            return it.taken or f"{it.mtime:020.3f}"
        if role == ROLE_SORT_STATE:
            order = {"error": 0, "new": 2, "queued": 3, "running": 3, "done": 4}
            return (0 if it.review and not it.validated else 1, order.get(it.status, 5), it.name.lower())
        if role == Qt.ToolTipRole:
            lines = [it.name, STATUS_LABELS.get(it.status, it.status)]
            if it.error:
                lines.append(f"Erreur : {it.error}")
            for iss in it.issues:
                lines.append(f"• {iss.get('message')}")
            return "\n".join(lines)
        if role == Qt.DecorationRole:
            return self.pixmap_for(it)
        return None

    def pixmap_for(self, it: PhotoItem) -> QPixmap | None:
        if self.show_after and it.id in self.after:
            return self.after[it.id]
        pm = self.thumbs.get(it.id)
        if pm is None and it.id not in self._requested and self.cache_dir is not None:
            self._requested.add(it.id)
            self.pool.start(ThumbJob(it.id, it.path, self.cache_dir / "miniatures", self.signals))
        return pm

    def set_after(self, pid: str, path: str | None) -> None:
        if path and Path(path).exists():
            pm = QPixmap(path)
            if not pm.isNull():
                self.after[pid] = pm
        else:
            self.after.pop(pid, None)
        self.item_changed(pid)

    def _on_thumb(self, pid: str, img: QImage) -> None:
        if not img.isNull():
            self.thumbs[pid] = QPixmap.fromImage(img)
        self.item_changed(pid)

    def item_changed(self, pid: str) -> None:
        for row, it in enumerate(self.items):
            if it.id == pid:
                idx = self.index(row)
                self.dataChanged.emit(idx, idx)
                break

    def row_of(self, pid: str) -> int:
        for row, it in enumerate(self.items):
            if it.id == pid:
                return row
        return -1


class PhotoFilterModel(QSortFilterProxyModel):
    FILTERS = {"all": "Toutes", "review": "À vérifier", "error": "Erreurs", "new": "Non traitées", "done": "Traitées"}
    SORTS = {"name": "Nom", "date": "Date de prise de vue", "state": "État du traitement"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "all"
        self.sort_key = "name"

    def set_filter(self, mode: str) -> None:
        self.mode = mode
        self.invalidateFilter()

    def set_sort(self, key: str) -> None:
        self.sort_key = key
        self.invalidate()
        self.sort(0)

    def filterAcceptsRow(self, row, parent):
        it: PhotoItem = self.sourceModel().index(row, 0, parent).data(ROLE_ITEM)
        if it is None:
            return False
        if self.mode == "review":
            return it.review and not it.validated
        if self.mode == "error":
            return it.status == "error"
        if self.mode == "new":
            return it.status in ("new", "queued", "running")
        if self.mode == "done":
            return it.status == "done"
        return True

    def lessThan(self, a, b):
        if self.sort_key == "date":
            return str(a.data(ROLE_SORT_DATE)) < str(b.data(ROLE_SORT_DATE))
        if self.sort_key == "state":
            return a.data(ROLE_SORT_STATE) < b.data(ROLE_SORT_STATE)
        return a.data(Qt.DisplayRole).lower() < b.data(Qt.DisplayRole).lower()


class PhotoDelegate(QStyledItemDelegate):
    def __init__(self, colors: dict, parent=None):
        super().__init__(parent)
        self.colors = colors

    def sizeHint(self, option, index):
        return QSize(150, 172)

    def paint(self, p: QPainter, option, index):
        it: PhotoItem = index.data(ROLE_ITEM)
        r = option.rect.adjusted(4, 4, -4, -4)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        sel = option.state & QStyle.State_Selected
        p.setPen(QColor(self.colors["highlight"]) if sel else QColor(self.colors["border"]))
        p.setBrush(QColor(self.colors["alt"]))
        p.drawRoundedRect(r, 8, 8)
        if sel:
            pen = p.pen()
            pen.setWidth(2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, 8, 8)
        img_r = QRect(r.x() + 6, r.y() + 6, r.width() - 12, r.height() - 32)
        pm = index.data(Qt.DecorationRole)
        if pm is not None and not pm.isNull():
            s = pm.size().scaled(img_r.size(), Qt.KeepAspectRatio)
            x = img_r.x() + (img_r.width() - s.width()) // 2
            y = img_r.y() + (img_r.height() - s.height()) // 2
            p.drawPixmap(QRect(x, y, s.width(), s.height()), pm)
        else:
            p.setPen(QColor(self.colors["muted"]))
            p.drawText(img_r, Qt.AlignCenter, "…")
        p.setPen(QColor(self.colors["text"]))
        name = option.fontMetrics.elidedText(it.name, Qt.ElideMiddle, r.width() - 30)
        p.drawText(QRect(r.x() + 8, r.bottom() - 24, r.width() - 30, 20), Qt.AlignVCenter | Qt.AlignLeft, name)
        # pastille d'état
        col = {"done": self.colors["ok"], "error": self.colors["err"], "running": self.colors["highlight"],
               "queued": self.colors["muted"]}.get(it.status)
        if it.review and not it.validated and it.status == "done":
            col = self.colors["warn"]
        if col:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(col))
            p.drawEllipse(QRect(r.right() - 18, r.bottom() - 19, 11, 11))
        if it.review and not it.validated:
            p.setBrush(QColor(self.colors["warn"]))
            p.setPen(Qt.NoPen)
            badge = QRect(r.right() - 30, r.y() + 10, 20, 20)
            p.drawEllipse(badge)
            p.setPen(QColor("white"))
            p.drawText(badge, Qt.AlignCenter, "!")
        p.restore()


class GalleryView(QListView):
    def __init__(self, colors: dict, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QListView.ExtendedSelection)
        self.setSpacing(2)
        self.setItemDelegate(PhotoDelegate(colors, self))
        self.setLayoutMode(QListView.Batched)
        self.setBatchSize(60)
