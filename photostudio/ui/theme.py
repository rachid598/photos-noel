"""Thèmes clair et sombre (style Fusion + feuille de style)."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#3b82f6"

THEMES = {
    "sombre": {
        "window": "#1e1f22", "base": "#26282c", "alt": "#2d3035", "text": "#e6e7e9", "muted": "#9aa0a6",
        "button": "#2f3237", "border": "#3a3d43", "panel": "#232528", "highlight": ACCENT, "viewer": "#161719",
        "ok": "#22c55e", "warn": "#f59e0b", "err": "#ef4444",
    },
    "clair": {
        "window": "#f3f4f6", "base": "#ffffff", "alt": "#f7f7f8", "text": "#1f2328", "muted": "#5f6670",
        "button": "#ffffff", "border": "#d0d4da", "panel": "#fafafa", "highlight": ACCENT, "viewer": "#e5e7eb",
        "ok": "#16a34a", "warn": "#d97706", "err": "#dc2626",
    },
}


def colors(name: str) -> dict:
    return THEMES.get(name, THEMES["sombre"])


def apply_theme(app: QApplication, name: str) -> dict:
    c = colors(name)
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["window"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["base"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["alt"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["button"]))
    pal.setColor(QPalette.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.Highlight, QColor(c["highlight"]))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipBase, QColor(c["base"]))
    pal.setColor(QPalette.ToolTipText, QColor(c["text"]))
    pal.setColor(QPalette.PlaceholderText, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(c["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(c["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QToolTip {{ color: {c['text']}; background: {c['base']}; border: 1px solid {c['border']};
                    padding: 6px; border-radius: 4px; }}
        QMainWindow::separator {{ background: {c['border']}; width: 1px; height: 1px; }}
        QToolBar {{ background: {c['panel']}; border-bottom: 1px solid {c['border']}; spacing: 4px; padding: 4px; }}
        QToolButton {{ padding: 5px 8px; border-radius: 6px; }}
        QToolButton:hover {{ background: {c['alt']}; }}
        QToolButton:checked {{ background: {c['highlight']}; color: white; }}
        QPushButton {{ padding: 6px 12px; border-radius: 6px; border: 1px solid {c['border']};
                       background: {c['button']}; }}
        QPushButton:hover {{ border-color: {c['highlight']}; }}
        QPushButton:disabled {{ color: {c['muted']}; }}
        QPushButton#primary {{ background: {c['highlight']}; color: white; border: none; font-weight: 600;
                               padding: 10px 14px; font-size: 14px; }}
        QPushButton#primary:disabled {{ background: {c['border']}; color: {c['muted']}; }}
        QPushButton#success {{ background: {c['ok']}; color: white; border: none; font-weight: 600;
                               padding: 10px 14px; font-size: 14px; }}
        QPushButton#success:disabled {{ background: {c['border']}; color: {c['muted']}; }}
        QGroupBox {{ border: 1px solid {c['border']}; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px;
                     font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
        QLabel#step {{ font-size: 13px; font-weight: 700; color: {c['highlight']}; }}
        QLabel#muted {{ color: {c['muted']}; }}
        QLabel#title {{ font-size: 15px; font-weight: 700; }}
        QListView, QListWidget, QTreeView {{ border: 1px solid {c['border']}; border-radius: 6px; }}
        QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 6px; }}
        QTabBar::tab {{ padding: 6px 7px; }}
        QTabBar::tab:selected {{ color: {c['highlight']}; font-weight: 600; }}
        QScrollArea {{ border: none; }}
        QStatusBar {{ background: {c['panel']}; border-top: 1px solid {c['border']}; }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: 5px; text-align: center; height: 16px; }}
        QProgressBar::chunk {{ background: {c['highlight']}; border-radius: 4px; }}
        QSlider::groove:horizontal {{ height: 4px; background: {c['border']}; border-radius: 2px; }}
        QSlider::handle:horizontal {{ background: {c['highlight']}; width: 14px; height: 14px; margin: -6px 0;
                                      border-radius: 7px; }}
        QComboBox {{ padding: 4px 8px; border: 1px solid {c['border']}; border-radius: 6px; background: {c['button']}; }}
    """)
    return c
