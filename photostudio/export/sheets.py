"""Planches imprimables A4 (plusieurs tirages d'une photo) et planches-contact."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

A4_MM = (210, 297)

LAYOUTS = {
    "2x10x15": ("2 tirages 10 × 15 cm", (100, 150), 2),
    "4x9x13": ("4 tirages 9 × 13 cm", (90, 130), 4),
    "6x6x9": ("6 tirages 6 × 9 cm", (60, 90), 6),
    "9x5x7": ("9 tirages 5 × 7 cm", (50, 70), 9),
    "16x3.5x4.5": ("16 photos 3,5 × 4,5 cm", (35, 45), 16),
}


def _px(mm: float, dpi: int) -> int:
    return round(mm / 25.4 * dpi)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttc", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _fill(img: Image.Image, w: int, h: int) -> Image.Image:
    """Recadrage centré (haut privilégié) pour remplir w×h sans déformation."""
    iw, ih = img.size
    s = max(w / iw, h / ih)
    nw, nh = round(iw * s), round(ih * s)
    im = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x = (nw - w) // 2
    y = min((nh - h) // 2, int((nh - h) * 0.2))
    return im.crop((x, y, x + w, y + h))


def print_sheet(photo: Image.Image, layout: str, dpi: int = 300, cut_marks: bool = True) -> Image.Image:
    """Planche A4 portrait avec plusieurs tirages d'une même photo."""
    _, (pw_mm, ph_mm), n = LAYOUTS[layout]
    W, H = _px(A4_MM[0], dpi), _px(A4_MM[1], dpi)
    sheet = Image.new("RGB", (W, H), "white")
    pw, ph = _px(pw_mm, dpi), _px(ph_mm, dpi)
    gap = _px(4, dpi)
    cols = max(1, (W - gap) // (pw + gap))
    rows = max(1, (H - gap) // (ph + gap))
    if layout == "2x10x15":  # deux 10×15 en paysage l'un au-dessus de l'autre
        pw, ph = _px(150, dpi), _px(100, dpi)
        cols, rows = 1, 2
    cols = min(cols, n)
    rows = min(rows, (n + cols - 1) // cols)
    ox = (W - cols * pw - (cols - 1) * gap) // 2
    oy = (H - rows * ph - (rows - 1) * gap) // 2
    tile = _fill(photo.convert("RGB"), pw, ph) if pw <= ph or photo.width > photo.height else None
    if tile is None:  # photo portrait dans une case paysage : on la tourne
        tile = _fill(photo.convert("RGB").rotate(90, expand=True), pw, ph)
    d = ImageDraw.Draw(sheet)
    count = 0
    for r in range(rows):
        for c in range(cols):
            if count >= n:
                break
            x, y = ox + c * (pw + gap), oy + r * (ph + gap)
            sheet.paste(tile, (x, y))
            if cut_marks:
                m = _px(2, dpi)
                for (cx, cy) in ((x, y), (x + pw, y), (x, y + ph), (x + pw, y + ph)):
                    d.line([(cx - m, cy), (cx - m // 3, cy)], fill=(150, 150, 150), width=2)
                    d.line([(cx + m // 3, cy), (cx + m, cy)], fill=(150, 150, 150), width=2)
                    d.line([(cx, cy - m), (cx, cy - m // 3)], fill=(150, 150, 150), width=2)
                    d.line([(cx, cy + m // 3), (cx, cy + m)], fill=(150, 150, 150), width=2)
            count += 1
    sheet.info["dpi"] = (dpi, dpi)
    return sheet


def contact_sheets(items: list[tuple[str, Image.Image]], title: str = "", cols: int = 5, rows: int = 6,
                   dpi: int = 150) -> list[Image.Image]:
    """Planches-contact A4 (miniatures + noms de fichiers), paginées."""
    W, H = _px(A4_MM[0], dpi), _px(A4_MM[1], dpi)
    margin = _px(10, dpi)
    head = _px(12, dpi)
    cw = (W - 2 * margin) // cols
    chh = (H - 2 * margin - head) // rows
    label_h = _px(5, dpi)
    font = _font(max(10, _px(2.6, dpi)))
    tfont = _font(max(12, _px(4, dpi)))
    pages = []
    per = cols * rows
    total_pages = max(1, (len(items) + per - 1) // per)
    for p in range(total_pages):
        page = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(page)
        d.text((margin, margin), f"{title}  —  page {p + 1}/{total_pages}", fill=(40, 40, 40), font=tfont)
        for i, (name, im) in enumerate(items[p * per:(p + 1) * per]):
            r, c = divmod(i, cols)
            x = margin + c * cw
            y = margin + head + r * chh
            th = im.copy()
            th.thumbnail((cw - 8, chh - label_h - 8), Image.Resampling.LANCZOS)
            page.paste(th.convert("RGB"), (x + (cw - th.width) // 2, y + (chh - label_h - th.height) // 2))
            label = name if len(name) <= 28 else name[:25] + "…"
            tw = d.textlength(label, font=font)
            d.text((x + (cw - tw) / 2, y + chh - label_h), label, fill=(60, 60, 60), font=font)
        page.info["dpi"] = (dpi, dpi)
        pages.append(page)
    return pages


def save_pdf(pages: list[Image.Image], path: str | Path, dpi: int) -> None:
    if not pages:
        return
    pages[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])
