"""
geo_windows.py — iki Hexagon karesinin coğrafi örtüşmesinden işleme pencereleri.

Streamlit'e bağımlı DEĞİLDİR (test edilebilir). Saf numpy.

MATLAB karşılığı: 2_extract/extInitTrans.m (örtüşme bölgesi) ve extChooseWindows.m.

Neden gerekli?
    Ardışık iki kare yerde onbinlerce piksel kaymış olarak örtüşür. Önceden her iki
    kareden de Stitch'te tıklanan köşelerin merkezindeki AYNI PİKSEL bölgesi
    kırpılıyordu; bunlar yerde farklı yerleri gösterdiğinden ORB eşleşmeleri kötü,
    rektifikasyon bozuk çıkıyordu. Burada her iki pencere, SpatialTrans (köşe
    koordinatlarından) ile yerde AYNI noktaya ortalanır.
"""

from __future__ import annotations

import numpy as np


def footprint_world(T, image_shape) -> np.ndarray:
    """Görüntü köşelerinin [boylam, enlem] karşılığı (4, 2): sol-üst, sağ-üst, sağ-alt, sol-alt."""
    h, w = int(image_shape[0]), int(image_shape[1])
    pts = np.array([[1, -1, 1], [w, -1, 1], [w, -h, 1], [1, -h, 1]], dtype=float).T
    return (np.asarray(T, dtype=float) @ pts)[:2].T


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ccw(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p if _signed_area(p) > 0 else p[::-1].copy()


def _cross(u, v) -> float:
    return u[0] * v[1] - u[1] * v[0]


def clip_convex_polygon(subject, clip) -> np.ndarray:
    """İki dışbükey çokgenin kesişimi (Sutherland–Hodgman). Boş ise (0, 2) dizi."""
    out = [tuple(p) for p in _ccw(subject)]
    clip = _ccw(clip)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        d = (b[0] - a[0], b[1] - a[1])

        def inside(p, a=a, d=d):
            return _cross(d, (p[0] - a[0], p[1] - a[1])) >= 0

        def inter(p, q, a=a, d=d):
            r = (q[0] - p[0], q[1] - p[1])
            den = _cross(d, r)
            t = _cross(d, (a[0] - p[0], a[1] - p[1])) / den
            return (p[0] + t * r[0], p[1] + t * r[1])

        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(inter(s, e))
                out.append(e)
            elif inside(s):
                out.append(inter(s, e))
            s = e
    return np.array(out, dtype=float).reshape(-1, 2)


def polygon_area(p) -> float:
    return abs(_signed_area(np.asarray(p, dtype=float))) if len(p) >= 3 else 0.0


def polygon_centroid(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    a = _signed_area(p)
    if abs(a) < 1e-18:
        raise ValueError("Örtüşme bölgesinin alanı sıfır.")
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    return np.array([np.sum((x + x1) * cr), np.sum((y + y1) * cr)]) / (6.0 * a)


def point_in_convex(pt, poly) -> bool:
    poly = _ccw(poly)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if _cross(b - a, np.asarray(pt, dtype=float) - a) < -1e-12:
            return False
    return True


def _window_around(cx: float, cy: float, h: int, w: int, size: int) -> np.ndarray:
    """(cx, cy) merkezli, görüntü içinde kalan size×size pencere (1-tabanlı, kapsayıcı)."""
    half = size // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x0 = min(max(1, x0), max(1, w - size))
    y0 = min(max(1, y0), max(1, h - size))
    return np.array([[x0, y0], [min(w, x0 + size), min(h, y0 + size)]], dtype=float)


def overlap_windows(T_l, T_r, shape_l, shape_r, size: int = 6000,
                    center_lonlat=None) -> dict:
    """
    İki karenin yerde örtüştüğü bölgenin (veya verilen merkezin) etrafında pencere seçer.

    Parametreler
    ----------
    T_l, T_r      : (3, 3) görüntü→[boylam, enlem] (köşe koordinatlarından)
    shape_l/r     : (yükseklik, genişlik)
    size          : pencere kenarı (piksel)
    center_lonlat : (boylam, enlem) veya None (None → örtüşmenin ağırlık merkezi)

    Döndürür: dict(win_l, win_r [[x_min,y_min],[x_max,y_max]] 1-tabanlı, center_lonlat,
                   overlap_frac_l, overlap_frac_r)
    Hata: örtüşme yoksa veya verilen merkez örtüşmenin dışındaysa ValueError.
    """
    poly_l = footprint_world(T_l, shape_l)
    poly_r = footprint_world(T_r, shape_r)
    inter = clip_convex_polygon(poly_l, poly_r)
    area = polygon_area(inter)
    if len(inter) < 3 or area <= 0:
        raise ValueError(
            "İki karenin köşe koordinatları örtüşmüyor. Koordinatları ve karelerin "
            "bir stereo çift olup olmadığını kontrol edin.")

    if center_lonlat is None:
        center = polygon_centroid(inter)
    else:
        center = np.asarray(center_lonlat, dtype=float)
        if not point_in_convex(center, inter):
            raise ValueError(
                f"Pencere merkezi (boylam {center[0]:.4f}, enlem {center[1]:.4f}) "
                "iki karenin örtüşme bölgesinin dışında.")

    wins = []
    for T, shape in ((T_l, shape_l), (T_r, shape_r)):
        h, w = int(shape[0]), int(shape[1])
        xy = np.linalg.solve(np.asarray(T, dtype=float),
                             np.array([center[0], center[1], 1.0]))
        wins.append(_window_around(xy[0], -xy[1], h, w, size))

    return {
        "win_l": wins[0], "win_r": wins[1],
        "center_lonlat": (float(center[0]), float(center[1])),
        "overlap_frac_l": area / polygon_area(poly_l),
        "overlap_frac_r": area / polygon_area(poly_r),
    }
