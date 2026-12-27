"""
canvas_utils.py — streamlit-drawable-canvas çıktısını piksel koordinatlarına çevirir.

Streamlit'e bağımlı DEĞİLDİR (test edilebilir). app.py bunu kullanır.

Neden ayrı bir modül?
    streamlit-drawable-canvas 0.13.0 (Streamlit ≥ 1.53, Components v2) Fabric.js 6
    kullanır; "point" modu şu nesneyi üretir (Fabric 6.9.1 ile doğrulandı):

        {"type": "Circle", "left": x - (r + strokeWidth/2), "top": y,
         "originX": "left", "originY": "center", "radius": r, "strokeWidth": sw, ...}

    Eski sürümler (≤ 0.9.x, Fabric 4) tipi küçük harfle ("circle") döndürür.
    Eski ayrıştırıcı yalnızca küçük harfli tipleri tanıdığı için 0.13.0'da HİÇBİR
    noktayı bulamıyor ve arayüz sürekli "0/2 köşe seçildi" diyordu. Ayrıca nokta
    merkezini `(left + r, top + r)` diye hesaplıyordu; bu, Y'de r piksel kayma verir.
"""

from __future__ import annotations

# Fabric.js: left/top, nesne kutusunun originX/originY ile belirtilen noktasıdır.
_ORIGIN_OFFSET = {"left": 0.0, "top": 0.0, "center": 0.5, "right": 1.0, "bottom": 1.0}


def circle_center(obj: dict) -> tuple[float, float]:
    """
    Fabric.js Circle nesnesinin merkezi (canvas pikseli).

    Kutu boyutu = (2·yarıçap + çizgi_kalınlığı)·ölçek; merkez, origin'e göre
    `left/top`'tan kutu boyutunun yarısı eksi origin payı kadar uzaktadır.
    """
    r = float(obj.get("radius", 0) or 0)
    sw = float(obj.get("strokeWidth", 0) or 0)
    sx = float(obj.get("scaleX", 1) or 1)
    sy = float(obj.get("scaleY", 1) or 1)
    w = (2.0 * r + sw) * sx
    h = (2.0 * r + sw) * sy
    ox = _ORIGIN_OFFSET.get(obj.get("originX", "left"), 0.0)
    oy = _ORIGIN_OFFSET.get(obj.get("originY", "top"), 0.0)
    left = float(obj.get("left", 0) or 0)
    top = float(obj.get("top", 0) or 0)
    return left + (0.5 - ox) * w, top + (0.5 - oy) * h


def parse_canvas_points(objects: list | None, display_scale: float = 1.0) -> list:
    """
    st_canvas "point" modundan gelen nesneleri önizleme piksel uzayına çevirir.

    Desteklenen biçimler (tip büyük/küçük harf duyarsız):
      - "Circle" / "circle" / "point" : 0.13.0 ve eski sürümlerdeki nokta nesnesi
      - "Path" / "path"               : eski bir sürümün nokta temsili ([["M", x, y], ...])

    Parametreler
    ----------
    objects       : result.json_data["objects"]
    display_scale : canvas_piksel / önizleme_piksel

    Döndürür: [[x, y], ...] — önizleme piksel uzayında, çizim sırasıyla.
    """
    if display_scale <= 0:
        raise ValueError(f"display_scale > 0 olmalı: {display_scale}")

    pts: list = []
    for obj in objects or []:
        if not isinstance(obj, dict):
            continue
        kind = str(obj.get("type", "")).lower()

        if kind in ("circle", "point"):
            try:
                cx, cy = circle_center(obj)
            except (TypeError, ValueError):
                continue
            pts.append([cx / display_scale, cy / display_scale])

        elif kind == "path":
            for cmd in obj.get("path", []):
                if isinstance(cmd, list) and len(cmd) >= 3 and cmd[0] in ("M", "L"):
                    try:
                        pts.append([float(cmd[1]) / display_scale,
                                    float(cmd[2]) / display_scale])
                        break      # her path nesnesi = 1 nokta
                    except (TypeError, ValueError):
                        continue

    return pts
