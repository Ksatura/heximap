"""
utils.py

MATLAB kaynak dosyaları:
  - main/shared/makeRotMat.m
  - main/shared/triangulate.m
  - main/shared/fileExchange/voicebox/rotro2eu.m
  - main/shared/getFiles.m

Açıklama:
  Paylaşılan yardımcı fonksiyonlar. Rotasyon matrisleri, 3D üçgenleme,
  Euler açı dönüşümü ve dosya listeleme işlemleri.

Bağımlılıklar:
  - numpy  (pip install numpy)
  - scipy  (pip install scipy)
"""

import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path


# ===========================================================================
# MAKE ROT MAT
# MATLAB karşılığı: shared/makeRotMat.m
# ===========================================================================

def make_rot_mat(rx_deg, ry_deg, rz_deg):
    """
    3 Euler açısından rotasyon matrisi üretir (ZYX sırası).

    MATLAB imzası:
        mR = makeRotMat(dRx, dRy, dRz, 'deg')

    Parametreler
    ----------
    rx_deg, ry_deg, rz_deg : float  — derece cinsinden Euler açıları

    Döndürür
    -------
    R : np.ndarray, shape (3, 3)
    """
    rx = np.radians(rx_deg)
    ry = np.radians(ry_deg)
    rz = np.radians(rz_deg)

    # X ekseni etrafında rotasyon
    Rx = np.array([
        [1,       0,        0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx),  np.cos(rx)],
    ])

    # Y ekseni etrafında rotasyon
    Ry = np.array([
        [ np.cos(ry), 0, np.sin(ry)],
        [0,           1,           0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])

    # Z ekseni etrafında rotasyon
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz),  np.cos(rz), 0],
        [0,           0,          1],
    ])

    # MATLAB sırası: Rx * Ry * Rz
    return Rx @ Ry @ Rz


# ===========================================================================
# ROTRO2EU — Rotasyon Matrisi → Euler Açıları
# MATLAB karşılığı: shared/fileExchange/voicebox/rotro2eu.m
# ===========================================================================

def rotro2eu(convention, R):
    """
    3x3 rotasyon matrisini Euler açılarına dönüştürür.

    MATLAB imzası:
        e = rotro2eu('zyx', mR)

    Parametreler
    ----------
    convention : str  — eksen sırası, örn. 'zyx', 'zxz'
    R          : np.ndarray, shape (3, 3)

    Döndürür
    -------
    e : np.ndarray, shape (3,)  — radyan cinsinden Euler açıları
    """
    # make_rot_mat(rx,ry,rz) = Rx*Ry*Rz = XYZ extrinsic konvansiyonu
    # scipy XYZ ile birebir eslesir, (rx,ry,rz) sırasında radyan döndürür
    rot = Rotation.from_matrix(R)
    angles = rot.as_euler("XYZ", degrees=False)
    return angles


# ===========================================================================
# TRIANGULATE — DLT ile 3D Üçgenleme
# MATLAB karşılığı: shared/triangulate.m
# ===========================================================================

def triangulate(pts1, pts2, P1, P2, K1, K2, compute_error=False):
    """
    Doğrusal yöntemle (DLT / Hartley-Zisserman) 3D nokta koordinatlarını
    hesaplar.

    MATLAB imzası:
        [mPts3D, vError] = triangulate(mPts1, mPts2, mP1, mP2, mK1, mK2, lE)

    Parametreler
    ----------
    pts1, pts2      : np.ndarray, shape (3, N)  — homojen görüntü noktaları
    P1, P2          : np.ndarray, shape (3, 4)  — kamera poz matrisleri
    K1, K2          : np.ndarray, shape (3, 3)  — kamera iç parametre matrisleri
    compute_error   : bool — True ise yeniden projeksiyon hatası hesaplanır

    Döndürür
    -------
    pts3d  : np.ndarray, shape (4, N)  — homojen 3D noktalar
    error  : np.ndarray, shape (4*N,) veya [] — yeniden projeksiyon hatası
    """
    # Orijinal noktaları sakla (hata hesabı için)
    if compute_error:
        pts1_orig = pts1.copy()
        pts2_orig = pts2.copy()

    # Görüntü noktalarını kamera koordinatlarına dönüştür
    pts1_n = np.linalg.solve(K1, pts1)   # K1^-1 * pts1
    pts2_n = np.linalg.solve(K2, pts2)   # K2^-1 * pts2

    n = pts1.shape[1]
    pts3d = np.zeros((4, n))

    for i in range(n):
        # DLT matrisi A (4x4)
        A = np.array([
            pts1_n[0, i] * P1[2, :] - P1[0, :],
            pts1_n[1, i] * P1[2, :] - P1[1, :],
            pts2_n[0, i] * P2[2, :] - P2[0, :],
            pts2_n[1, i] * P2[2, :] - P2[1, :],
        ])

        # Satırları normalize et
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        A_norm = A / norms

        # En küçük tekil değere karşılık gelen tekil vektör
        _, _, Vt = np.linalg.svd(A_norm)
        pt = Vt[-1]                    # son satır = en küçük sv

        # Homojen normalleştirme
        if pt[3] != 0:
            pt = pt / pt[3]
        pts3d[:, i] = pt

    if compute_error:
        # 3D noktaları kamera 1 düzlemine yeniden projekte et
        pts1_r = K1 @ P1[:3, :] @ pts3d
        pts1_r = pts1_r / pts1_r[2:3, :]

        # 3D noktaları kamera 2 düzlemine yeniden projekte et
        pts2_r = K2 @ P2[:3, :] @ pts3d
        pts2_r = pts2_r / pts2_r[2:3, :]

        # Öklid mesafeleri
        e1 = np.sqrt((pts1_orig - pts1_r) ** 2)
        e2 = np.sqrt((pts2_orig - pts2_r) ** 2)
        error = np.concatenate([
            e1[0], e1[1], e2[0], e2[1]
        ])
        error = np.nan_to_num(error, nan=0.0)
    else:
        error = np.array([])

    return pts3d, error


# ===========================================================================
# ABSOR — Horn Kuaterniyon Yöntemi ile Nokta Bulutu Hizalama
# MATLAB karşılığı: shared/absor.m  (Matlab File Exchange: Arun 1987 / Horn 1987)
#
# Kaynak: K.S. Arun, T.S. Huang, S.D. Blostein, "Least-Squares Fitting of
#         Two 3-D Point Sets", IEEE TPAMI, 1987.
#         B.K.P. Horn, "Closed-form solution of absolute orientation using
#         unit quaternions", JOSA A, 1987.
# ===========================================================================

def absor(pts_src, pts_dst, weights=None, do_scale=False):
    """
    Horn kuaterniyon yöntemiyle iki 3D nokta bulutu arasındaki en küçük
    kareler dönüşümünü (R, t, s) hesaplar.

    MATLAB imzası:
        [regParams, Bfit, ErrorStats] = absor(A, B, ...)

    Parametreler
    ----------
    pts_src  : np.ndarray, shape (3, N)  — hareketli nokta bulutu (A)
    pts_dst  : np.ndarray, shape (3, N)  — sabit referans bulutu (B)
    weights  : np.ndarray, shape (N,) veya None  — nokta ağırlıkları
    do_scale : bool  — True ise ölçek de tahmin edilir (7-DOF)

    Döndürür
    -------
    M : np.ndarray, shape (4, 4)  — homojen dönüşüm matrisi [R|t; 0 1]
        B ≈ M[:3,:3] @ A + M[:3,3]
    """
    pts_src = np.array(pts_src, dtype=float)
    pts_dst = np.array(pts_dst, dtype=float)

    if pts_src.shape != pts_dst.shape:
        raise ValueError(
            f"Nokta bulutu boyutları uyuşmuyor: "
            f"{pts_src.shape} vs {pts_dst.shape}"
        )
    if pts_src.shape[1] < 3:
        raise ValueError("En az 3 nokta çifti gerekli.")

    n = pts_src.shape[1]

    # --- Ağırlıklar ---
    if weights is None:
        w = np.ones(n) / n
    else:
        w = np.array(weights, dtype=float)
        w = w / w.sum()

    # --- Ağırlıklı ağırlık merkezi ---
    mu_src = (pts_src * w).sum(axis=1)   # (3,)
    mu_dst = (pts_dst * w).sum(axis=1)

    # --- Merkezlenmiş noktalar ---
    src_c = pts_src - mu_src[:, None]
    dst_c = pts_dst - mu_dst[:, None]

    # --- Çapraz kovaryans matrisi H (3x3) ---
    H = (src_c * w) @ dst_c.T            # (3,3)

    # --- SVD ile rotasyon ---
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])            # yansıma düzeltmesi
    R = Vt.T @ D @ U.T                    # (3,3)

    # --- İsteğe bağlı ölçek (Horn 1987, denklem 26) ---
    if do_scale:
        var_src = float(((src_c ** 2) * w).sum())
        scale = float((S * D.diagonal()).sum()) / (var_src + 1e-12)
    else:
        scale = 1.0

    # --- Öteleme ---
    t = mu_dst - scale * R @ mu_src       # (3,)

    # --- (4,4) homojen matris ---
    M = np.eye(4)
    M[:3, :3] = scale * R
    M[:3,  3] = t

    return M


def estimate_transform_ransac(pts_src, pts_dst,
                               max_iter=500, inlier_thr=5.0,
                               min_inliers=6, do_scale=False,
                               seed=42):
    """
    RANSAC ile dayanıklı nokta bulutu hizalaması.

    Temel hipotez: rastgele 3 nokta çiftinden absor ile dönüşüm tahmin et,
    kalan tüm noktalar üzerinde residual hesapla, en çok inlier'ı tutan
    çözümü kabul et, ardından tüm inlier'larla absor yeniden çalıştır.

    Parametreler
    ----------
    pts_src    : np.ndarray, shape (3, N)
    pts_dst    : np.ndarray, shape (3, N)
    max_iter   : int    — RANSAC iterasyon sayısı
    inlier_thr : float  — inlier eşiği (metre)
    min_inliers: int    — minimum inlier sayısı
    do_scale   : bool
    seed       : int    — tekrarlanabilirlik için

    Döndürür
    -------
    M : np.ndarray, shape (4, 4)  — en iyi dönüşüm (absor ile rafine edilmiş)
    """
    rng   = np.random.default_rng(seed)
    n     = pts_src.shape[1]
    k     = max(3, min_inliers // 2)   # hipotez için minimum örnek boyutu

    best_inliers = np.array([], dtype=int)
    best_M       = np.eye(4)

    for _ in range(max_iter):
        idx = rng.choice(n, size=k, replace=False)
        try:
            M_hyp = absor(pts_src[:, idx], pts_dst[:, idx],
                          do_scale=do_scale)
        except (np.linalg.LinAlgError, ValueError):
            continue

        # Tüm noktalara uygula
        pts_t = M_hyp[:3, :3] @ pts_src + M_hyp[:3, 3:4]
        residuals = np.linalg.norm(pts_t - pts_dst, axis=0)
        inliers   = np.where(residuals < inlier_thr)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_M       = M_hyp

        # Erken çıkış: tüm noktalar inlier
        if len(best_inliers) == n:
            break

    # Yeterli inlier varsa rafine et
    if len(best_inliers) >= min_inliers:
        try:
            best_M = absor(pts_src[:, best_inliers],
                           pts_dst[:, best_inliers],
                           do_scale=do_scale)
        except (np.linalg.LinAlgError, ValueError):
            pass   # hipotez çözümünü koru

    return best_M


# ===========================================================================
# GET FILES — Özyinelemeli Dosya Listeleme
# MATLAB karşılığı: shared/getFiles.m
# ===========================================================================

def get_files(directory, extension):
    """
    Belirtilen klasör ve alt klasörlerindeki dosyaları özyinelemeli olarak
    listeler.

    MATLAB imzası:
        cFiles = getFiles(strDir, strExt)

    Parametreler
    ----------
    directory : str  — aranacak kök klasör
    extension : str  — dosya uzantısı veya son eki, örn. 'Left.mat', '.npz'

    Döndürür
    -------
    list of str  — tam dosya yolları, sıralı
    """
    results = []
    root = Path(directory)

    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name.endswith(extension):
            results.append(str(path))

    return results


# ===========================================================================
# BASIT TEST
# ===========================================================================

if __name__ == '__main__':
    print("utils.py — Temel testler\n")

    # -------------------------------------------------------------------
    # TEST 1: make_rot_mat
    # -------------------------------------------------------------------
    print("TEST 1: make_rot_mat")
    R = make_rot_mat(0, 0, 0)
    assert np.allclose(R, np.eye(3)), "Sıfır rotasyon birim matris olmalı"

    R90 = make_rot_mat(90, 0, 0)
    expected = np.array([[1,0,0],[0,0,-1],[0,1,0]])
    assert np.allclose(R90, expected, atol=1e-10), \
        f"90° X rotasyonu hatalı:\n{R90}"
    print("  Sıfır rotasyon   : birim matris ✓")
    print("  90° X rotasyonu  : doğru ✓")
    print("  TEST 1 BASARILI ✓\n")

    # -------------------------------------------------------------------
    # TEST 2: rotro2eu (gidiş-dönüş kontrolü)
    # -------------------------------------------------------------------
    print("TEST 2: rotro2eu")
    angles_in = np.array([15.0, -5.0, 30.0])   # derece
    R_test = make_rot_mat(*angles_in)
    angles_out = rotro2eu('zyx', R_test)         # radyan

    # Geri dönüşüm: rotro2eu → make_rot_mat
    R_back = make_rot_mat(
        np.degrees(angles_out[0]),
        np.degrees(angles_out[1]),
        np.degrees(angles_out[2]),
    )
    assert np.allclose(R_test, R_back, atol=1e-8), \
        "Gidiş-dönüş rotasyon matrisi uyuşmuyor"
    print(f"  Giriş (derece)   : {angles_in}")
    print(f"  Çıkış (radyan)   : {np.round(angles_out, 4)}")
    print(f"  Gidiş-dönüş hata : {np.max(np.abs(R_test - R_back)):.2e}")
    print("  TEST 2 BASARILI ✓\n")

    # -------------------------------------------------------------------
    # TEST 3: triangulate
    # -------------------------------------------------------------------
    print("TEST 3: triangulate")

    # Basit kamera kurulumu: iki kamera yan yana
    K = np.array([[1000, 0, 320],
                  [0, 1000, 240],
                  [0,    0,   1]], dtype=float)

    P1 = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0]], dtype=float)
    P2 = np.array([[1,0,0,-100],[0,1,0,0],[0,0,1,0]], dtype=float)

    # Gerçek 3D noktalar
    pts_true = np.array([
        [10, -5, 20],
        [ 0,  0, 50],
        [30, 10, 80],
    ], dtype=float).T   # (3, N)
    pts_true_h = np.vstack([pts_true, np.ones((1, pts_true.shape[1]))])

    # Görüntü projeksiyonları
    proj1 = K @ P1 @ pts_true_h
    proj1 /= proj1[2:3]
    proj2 = K @ P2 @ pts_true_h
    proj2 /= proj2[2:3]

    # Üçgenleme
    pts3d, error = triangulate(proj1, proj2, P1, P2, K, K,
                               compute_error=True)

    # Homojen → 3D karşılaştırma
    pts3d_xyz = pts3d[:3] / pts3d[3:4]
    max_err = np.max(np.abs(pts3d_xyz - pts_true))

    print(f"  Gerçek 3D noktalar     :\n{pts_true.T}")
    print(f"  Üçgenlenen 3D noktalar :\n{pts3d_xyz.T.round(4)}")
    print(f"  Maksimum koordinat hatası : {max_err:.6f}")
    print(f"  Yeniden projeksiyon hatası (ort): {error.mean():.6f}")
    print("  TEST 3 BASARILI ✓\n" if max_err < 0.01
          else "  TEST 3 BASARISIZ ✗\n")

    # -------------------------------------------------------------------
    # TEST 4: get_files
    # -------------------------------------------------------------------
    print("TEST 4: get_files")
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        # Test dosyaları oluştur
        (Path(tmpdir) / 'Left.npz').touch()
        (Path(tmpdir) / 'Right.npz').touch()
        sub = Path(tmpdir) / 'sub'
        sub.mkdir()
        (sub / 'Left.npz').touch()
        (sub / 'other.txt').touch()

        files = get_files(tmpdir, 'Left.npz')

    print(f"  Bulunan dosya sayısı : {len(files)}")
    print("  TEST 4 BASARILI ✓\n" if len(files) == 2
          else "  TEST 4 BASARISIZ ✗\n")

    # -------------------------------------------------------------------
    # TEST 5: absor — bilinen dönüşümü geri çekme
    # -------------------------------------------------------------------
    print("TEST 5: absor (Horn kuaterniyon)")

    rng = np.random.default_rng(7)
    N = 30
    pts_A = rng.standard_normal((3, N)) * 50.0          # rastgele nokta bulutu

    # Bilinen dönüşüm: 15° X, -8° Y, 22° Z + [100, -200, 50] öteleme
    R_true = make_rot_mat(15.0, -8.0, 22.0)
    t_true = np.array([100.0, -200.0, 50.0])
    pts_B  = R_true @ pts_A + t_true[:, None]

    M = absor(pts_A, pts_B)

    R_est = M[:3, :3]
    t_est = M[:3, 3]
    # Matris farkı (arccos nümerik gürültüsünden bağımsız)
    rot_mat_err = np.max(np.abs(R_est - R_true))
    rot_err   = np.degrees(np.arccos(
        np.clip((np.trace(R_true.T @ R_est) - 1) / 2, -1, 1)
    ))
    trans_err = np.linalg.norm(t_true - t_est)

    print(f"  Rotasyon mat. hatası: {rot_mat_err:.2e}")
    print(f"  Rotasyon açı hatası : {rot_err:.2e}°")
    print(f"  Öteleme hatası      : {trans_err:.2e} m")
    ok5 = rot_mat_err < 1e-10 and trans_err < 1e-6
    print("  TEST 5 BASARILI ✓\n" if ok5 else "  TEST 5 BASARISIZ ✗\n")

    # -------------------------------------------------------------------
    # TEST 6: absor — 7-DOF (ölçekli)
    # -------------------------------------------------------------------
    print("TEST 6: absor ölçekli (7-DOF)")

    scale_true = 1.35
    pts_B_scaled = scale_true * R_true @ pts_A + t_true[:, None]
    M_s = absor(pts_A, pts_B_scaled, do_scale=True)

    scale_est = np.cbrt(np.linalg.det(M_s[:3, :3]))      # küp kök det → ölçek
    scale_err = abs(scale_true - scale_est)
    pts_fit   = M_s[:3, :3] @ pts_A + M_s[:3, 3:4]
    fit_err   = np.max(np.abs(pts_fit - pts_B_scaled))

    print(f"  Gerçek ölçek     : {scale_true}")
    print(f"  Tahmin edilen    : {scale_est:.6f}")
    print(f"  Ölçek hatası     : {scale_err:.2e}")
    print(f"  Uydurma hatası   : {fit_err:.2e}")
    ok6 = scale_err < 1e-6 and fit_err < 1e-6
    print("  TEST 6 BASARILI ✓\n" if ok6 else "  TEST 6 BASARISIZ ✗\n")

    # -------------------------------------------------------------------
    # TEST 7: estimate_transform_ransac — %30 aykırı nokta ile
    # -------------------------------------------------------------------
    print("TEST 7: estimate_transform_ransac (RANSAC, %30 outlier)")

    pts_C = pts_B.copy()
    n_outliers = N // 3
    outlier_idx = rng.choice(N, size=n_outliers, replace=False)
    pts_C[:, outlier_idx] += rng.standard_normal((3, n_outliers)) * 500.0

    M_r = estimate_transform_ransac(
        pts_A, pts_C,
        max_iter=1000, inlier_thr=1.0, min_inliers=6
    )
    R_r = M_r[:3, :3]
    t_r = M_r[:3, 3]

    rot_err_r   = np.degrees(np.arccos(
        np.clip((np.trace(R_true.T @ R_r) - 1) / 2, -1, 1)
    ))
    trans_err_r = np.linalg.norm(t_true - t_r)

    print(f"  Aykırı nokta sayısı: {n_outliers}/{N}")
    print(f"  Rotasyon hatası    : {rot_err_r:.4f}°")
    print(f"  Öteleme hatası     : {trans_err_r:.4f} m")
    ok7 = rot_err_r < 0.1 and trans_err_r < 0.1
    print("  TEST 7 BASARILI ✓\n" if ok7 else "  TEST 7 BASARISIZ ✗\n")
