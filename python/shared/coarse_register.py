"""
coarse_register.py — sağ görüntü penceresinin sol pencereye KABA hizalanması.

Streamlit'e bağımlı DEĞİLDİR (test edilebilir).

MATLAB karşılığı: 2_extract/extInitTrans.m (tam görüntülerle kaba eşleştirme).

Neden gerekli?
    `ext_stereo_rect._block_match`, sol görüntüyü bloklara bölüp her bloğu sağ görüntüde
    AYNI piksel konumunda, yalnızca ±200 px tamponla arar. Pencereler yalnızca köşe
    koordinatlarından hizalandığında (hata: km mertebesi = yüzlerce piksel) eşleşmeler
    çöker (sentetik testte 400 px hizasızlıkta inlier %95 → %4) ve `stereoRectifyUncalibrated`
    uç sonuçlar verir. Burada sol pencerenin merkezi, sağ görüntüde GENİŞ bir arama
    bölgesinde, düşük çözünürlükte global (bloksuz) özellik eşleştirmesiyle bulunur.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Herhangi bir sayısal görüntüyü yüzdelik kırpmayla 8 bite çevirir."""
    if img.dtype == np.uint8:
        return img
    a = img.astype(np.float32)
    lo, hi = np.nanpercentile(a, (1, 99))
    if hi <= lo:
        return np.zeros(img.shape, np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _detector(max_features: int):
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=max_features), cv2.NORM_HAMMING


def locate_window_center(img_l: np.ndarray, img_r_search: np.ndarray,
                         scale: int = 8, max_features: int = 4000,
                         min_inliers: int = 15, min_inlier_ratio: float = 0.2) -> dict:
    """
    Sol pencerenin MERKEZİNİN, geniş sağ arama bölgesindeki karşılığını bulur.

    Parametreler
    ----------
    img_l          : sol pencere (H_l, W_l)
    img_r_search   : sağ görüntüden geniş kırpım (sol pencereyi kapsaması beklenir)
    scale          : küçültme katsayısı (ölçekli koordinatlar tam çözünürlüğe geri çevrilir)

    Döndürür: dict(ok, center_xy [sağ arama bölgesinde, 0-tabanlı, tam çözünürlük px],
                   n_matches, n_inliers, scale_factor, rotation_deg, reason)
    """
    out = {"ok": False, "center_xy": None, "n_matches": 0, "n_inliers": 0,
           "scale_factor": None, "rotation_deg": None, "reason": ""}
    scale = max(1, int(scale))

    def prep(a):
        a = to_uint8(a)
        if scale > 1:
            a = cv2.resize(a, (max(1, a.shape[1] // scale), max(1, a.shape[0] // scale)),
                           interpolation=cv2.INTER_AREA)
        return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(a)

    a_l, a_r = prep(img_l), prep(img_r_search)
    det, norm = _detector(max_features)
    kp_l, d_l = det.detectAndCompute(a_l, None)
    kp_r, d_r = det.detectAndCompute(a_r, None)
    if d_l is None or d_r is None or len(kp_l) < 8 or len(kp_r) < 8:
        out["reason"] = "yeterli özellik noktası bulunamadı (dokusuz/bulutlu pencere?)"
        return out

    knn = cv2.BFMatcher(norm).knnMatch(d_l, d_r, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.8 * n.distance]
    out["n_matches"] = len(good)
    if len(good) < 8:
        out["reason"] = f"yetersiz eşleşme ({len(good)})"
        return out

    src = np.float32([kp_l[m.queryIdx].pt for m in good])
    dst = np.float32([kp_r[m.trainIdx].pt for m in good])
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=4.0, maxIters=5000,
                                          confidence=0.995)
    if M is None or mask is None:
        out["reason"] = "RANSAC dönüşüm bulamadı"
        return out
    n_in = int(mask.sum())
    out["n_inliers"] = n_in
    s_fac = float(np.hypot(M[0, 0], M[1, 0]))
    out["scale_factor"] = s_fac
    out["rotation_deg"] = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if n_in < min_inliers or n_in / len(good) < min_inlier_ratio:
        out["reason"] = f"düşük güven (inlier {n_in}/{len(good)})"
        return out
    if not 0.7 < s_fac < 1.4:
        out["reason"] = f"olası yanlış eşleşme (ölçek {s_fac:.2f})"
        return out

    c_l = np.array([a_l.shape[1] / 2.0, a_l.shape[0] / 2.0, 1.0])
    cx, cy = M @ c_l
    out["center_xy"] = (float(cx) * scale, float(cy) * scale)
    out["ok"] = True
    return out
