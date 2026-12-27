"""
corner_gcps.py — Hexagon karesinin köşe koordinatları (USGS EarthExplorer meta verisi).

Streamlit'e bağımlı DEĞİLDİR (test edilebilir).

MATLAB karşılığı: 2_extract/extControlPoints.m > inputCornerGCPs()

Neden gerekli?
    MATLAB'da bu 8 sayıdan hesaplanan `SpatialTrans` (görüntü → enlem/boylam)
      1. `extSortImages`   — stereo çiftin sol/sağ sırasını,
      2. `extInitTrans`    — iki karenin gerçek örtüşme bölgesini,
      3. `geoControlPoints`— (otomatik modda) başlangıç GCP'lerini
    belirler. Python portunda `SpatialTrans`, stitch'in yarılar arası `Transform`'undan
    türetiliyordu; bu coğrafi değil, yalnızca bir karenin içindeki birleştirme
    dönüşümüdür, dolayısıyla sıralama ve örtüşme anlamsızdı.

Giriş sırası (MATLAB iletişim kutusuyla aynı):
    [NW_enlem, NW_boylam, NE_enlem, NE_boylam, SE_enlem, SE_boylam, SW_enlem, SW_boylam]

Varsayım (MATLAB ile aynı): Hexagon karesi sol kenar = kuzey, sağ kenar = güney
olacak şekilde taranmıştır.
"""

from __future__ import annotations

import numpy as np

CORNER_NAMES = ("NW", "NE", "SE", "SW")
FIELD_LABELS = [f"{c} {k}" for c in CORNER_NAMES for k in ("Enlem", "Boylam")]


def parse_corner_values(values) -> tuple[list[float] | None, list[str]]:
    """
    8 değeri (str veya sayı) float listesine çevirir.

    Ondalık ayırıcı olarak ',' da kabul edilir. Döndürür: (değerler | None, hatalar).
    """
    values = list(values) if values is not None else []
    if len(values) != 8:
        return None, ["8 değer gerekli (NW/NE/SE/SW için enlem ve boylam)."]

    out: list[float] = []
    errors: list[str] = []
    for i, raw in enumerate(values):
        label = FIELD_LABELS[i]
        text = str(raw).strip().replace(",", ".")
        if not text:
            errors.append(f"{label}: boş.")
            continue
        try:
            v = float(text)
        except ValueError:
            errors.append(f"{label}: sayı değil ('{raw}').")
            continue
        if not np.isfinite(v):
            errors.append(f"{label}: sonlu bir sayı olmalı.")
            continue
        limit = 90.0 if i % 2 == 0 else 180.0
        if abs(v) > limit:
            errors.append(f"{label}: ±{limit:.0f} aralığında olmalı ({v}).")
            continue
        out.append(v)
    return (out if not errors else None), errors


def check_footprint(vals: list[float]) -> list[str]:
    """
    Köşelerin coğrafi olarak makul bir dörtgen oluşturup oluşturmadığını denetler
    (NW/NE kuzeyde, NW/SW batıda; boyut sınırları). Hata listesi döndürür.
    """
    nw_lat, nw_lon, ne_lat, ne_lon, se_lat, se_lon, sw_lat, sw_lon = vals
    errors: list[str] = []

    if min(nw_lat, ne_lat) <= max(sw_lat, se_lat):
        errors.append("NW/NE enlemleri SW/SE enlemlerinden büyük olmalı "
                      "(köşeler yer değiştirmiş olabilir).")
    if max(abs(nw_lon - ne_lon), abs(sw_lon - se_lon)) > 180:
        errors.append("Tarih değişim çizgisini geçen kareler desteklenmiyor.")
    elif (nw_lon + sw_lon) / 2 >= (ne_lon + se_lon) / 2:
        errors.append("NW/SW boylamları NE/SE boylamlarından küçük olmalı "
                      "(köşeler yer değiştirmiş olabilir).")

    lat_span = (nw_lat + ne_lat) / 2 - (sw_lat + se_lat) / 2
    lon_span = (ne_lon + se_lon) / 2 - (nw_lon + sw_lon) / 2
    if not errors:
        for name, span in (("Kuzey–güney", lat_span), ("Doğu–batı", lon_span)):
            if not (0.05 <= span <= 8.0):
                errors.append(f"{name} uzunluğu {span:.3f}° — beklenen aralık 0.05–8°; "
                              "değerleri kontrol edin.")
    return errors


def corners_to_array(vals: list[float]) -> np.ndarray:
    """MATLAB girişinden (4, 2) dizi: [boylam, enlem], sırayla [NE, SE, SW, NW]."""
    nw_lat, nw_lon, ne_lat, ne_lon, se_lat, se_lon, sw_lat, sw_lon = vals
    return np.array([[ne_lon, ne_lat],
                     [se_lon, se_lat],
                     [sw_lon, sw_lat],
                     [nw_lon, nw_lat]], dtype=float)


def spatial_transform_from_corners(corner_arr, image_shape) -> np.ndarray:
    """
    Görüntü → [boylam, enlem] afin dönüşümü (3×3 homojen).

    T @ [x, -y, 1] = [boylam, enlem, 1]  (x, y 1-tabanlı piksel; y işareti MATLAB
    ile uyumlu olarak ters). Eşleşme: sol-üst↔NE, sağ-üst↔SE, sağ-alt↔SW, sol-alt↔NW
    (sol kenar = kuzey varsayımı). 4 köşeden en küçük kareler afin uyumu.

    MATLAB `cp2tform(...,'nonreflective similarity')` kullanır; derece birimlerinde
    boylam/enlem ölçekleri farklı olduğundan burada genel afin tercih edilir.
    """
    h, w = int(image_shape[0]), int(image_shape[1])
    pts_img = np.array([[1, -1], [w, -1], [w, -h], [1, -h]], dtype=float)
    pts_wld = np.asarray(corner_arr, dtype=float)
    A = np.hstack([pts_img, np.ones((4, 1))])
    params, *_ = np.linalg.lstsq(A, pts_wld, rcond=None)   # (3, 2)
    T = np.eye(3)
    T[0, :] = params[:, 0]
    T[1, :] = params[:, 1]
    return T


def corner_residual_deg(T, corner_arr, image_shape) -> float:
    """Dönüşümün 4 köşedeki en büyük artığı (derece) — girdi tutarlılığı göstergesi."""
    h, w = int(image_shape[0]), int(image_shape[1])
    pts = np.array([[1, -1, 1], [w, -1, 1], [w, -h, 1], [1, -h, 1]], dtype=float).T
    mapped = (np.asarray(T) @ pts)[:2].T
    return float(np.max(np.abs(mapped - np.asarray(corner_arr, dtype=float))))
