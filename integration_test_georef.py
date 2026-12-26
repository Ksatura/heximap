"""
integration_test_georef.py

Georef aşaması entegrasyon testi.
MATLAB karşılıkları: main/3_georef/geoOptimize.m ve bağımlıları

Çalıştırma:
    python integration_test_georef.py

Bağımlılıklar:
    pip install numpy scipy pyproj open3d   (open3d opsiyonel)

Repo yapısı varsayımı:
    <repo>/
        main/
            3_georef/
                geo_optimize.py   ← test edilen modül
            shared/
                utils.py          ← make_rot_mat
"""

import sys
import tempfile
import warnings
import traceback
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Modül keşfi: repo kökünü sys.path'e ekle
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
GEOREF_DIR = REPO_ROOT / "python" / "3_georef"
SHARED_DIR = REPO_ROOT / "python" / "shared"

for p in [GEOREF_DIR, SHARED_DIR, REPO_ROOT]:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

try:
    from geo_optimize import (
        ll2utm, utm2ll,
        points2grid,
        compute_normals,
        geo_sample_points,
        transform_using_solver_var,
        optimize_dem,
        align_dem,
        geo_opti_trans,
        geo_init_trans,
        geo_apply_trans,
        geo_get_ref_dem,
        prepare_unstable_mask,
        curvature_correction,
        HAS_OPEN3D,
    )
except ImportError as e:
    print(f"[HATA] geo_optimize.py yüklenemedi: {e}")
    print("  Repo kökünü doğrulayın ve bağımlılıkları kurun.")
    sys.exit(1)

from utils import absor  # noqa: E402

# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------
PASS = "BASARILI ✓"
FAIL = "BASARISIZ ✗"

results: list[tuple[str, bool, str]] = []


def run_test(name: str, fn):
    """Tek bir test fonksiyonunu çalıştırır, sonucu kaydeder."""
    try:
        msg = fn()
        ok = True
    except AssertionError as e:
        msg = f"AssertionError: {e}"
        ok = False
    except Exception as e:
        msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        ok = False

    label = PASS if ok else FAIL
    print(f"  {label}  {f'({msg})' if msg else ''}")
    results.append((name, ok, msg or ""))


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ===========================================================================
# TEST 1 — ll2utm / utm2ll gidiş-dönüş
# ===========================================================================
def test_ll2utm_roundtrip():
    section("TEST 1 · ll2utm / utm2ll gidiş-dönüş")

    pts_ll = np.array([
        [30.5, 39.8],
        [31.2, 40.1],
        [29.8, 38.5],
        [28.0, 37.0],
    ])

    run_test("ll2utm temel dönüşüm", lambda: _t1_basic(pts_ll))
    run_test("ll2utm gidiş-dönüş hata < 1e-6 derece", lambda: _t1_roundtrip(pts_ll))
    run_test("ll2utm güney yarımküre", _t1_south)
    run_test("ll2utm NaN satırları korunur", _t1_nan)


def _t1_basic(pts_ll):
    pts_utm, zone, hemi = ll2utm(pts_ll.copy())
    assert 30 <= zone <= 40, f"Beklenmeyen UTM dilimi: {zone}"
    assert hemi == 'N', f"Beklenen 'N', alınan '{hemi}'"
    assert pts_utm.shape == pts_ll.shape
    return f"dilim={zone}{hemi}"


def _t1_roundtrip(pts_ll):
    pts_utm, zone, hemi = ll2utm(pts_ll.copy())
    pts_back = utm2ll(pts_utm.copy(), zone, hemi)
    err = np.max(np.abs(pts_back[:, :2] - pts_ll))
    assert err < 1e-6, f"Hata çok büyük: {err:.2e} derece"
    return f"maks_hata={err:.2e}°"


def _t1_south():
    pts = np.array([[-43.2, -22.9], [-46.6, -23.5]])  # Brezilya
    pts_utm, zone, hemi = ll2utm(pts.copy())
    assert hemi == 'S', f"Beklenen 'S', alınan '{hemi}'"
    pts_back = utm2ll(pts_utm.copy(), zone, hemi)
    err = np.max(np.abs(pts_back[:, :2] - pts))
    assert err < 1e-6
    return f"dilim={zone}{hemi}"


def _t1_nan():
    pts = np.array([[30.0, 40.0], [np.nan, np.nan], [31.0, 39.0]])
    pts_utm, _, _ = ll2utm(pts.copy())
    assert np.isnan(pts_utm[1, 0]), "NaN satırı korunmadı"
    return "NaN satırı sağlam"


# ===========================================================================
# TEST 2 — points2grid
# ===========================================================================
def test_points2grid():
    section("TEST 2 · points2grid")

    run_test("sparse — ızgara boyutu", _t2_shape)
    run_test("sparse — değer tutarlılığı", _t2_values)
    run_test("sparse — boş bölge NaN", _t2_nan_region)
    run_test("sparse — sınır dışı noktalar yok sayılır", _t2_oob)
    run_test("interp — ızgara oluşur", _t2_interp)


def _make_grid_axes(nx=10, ny=8):
    vX = np.arange(0.0, nx * 10.0, 10.0)
    vY = np.arange((ny - 1) * 10.0, -1.0, -10.0)
    return vX, vY


def _t2_shape():
    vX, vY = _make_grid_axes()
    mX, mY = np.meshgrid(vX, vY)
    z = np.ones_like(mX)
    pts = np.vstack([mX.ravel(), mY.ravel(), z.ravel()])
    grid = points2grid(pts, vX, vY, 'sparse')
    assert grid.shape == (len(vY), len(vX))
    return f"{grid.shape}"


def _t2_values():
    vX, vY = _make_grid_axes()
    mX, mY = np.meshgrid(vX, vY)
    z = np.sin(mX / 30) + np.cos(mY / 30)
    pts = np.vstack([mX.ravel(), mY.ravel(), z.ravel()])
    grid = points2grid(pts, vX, vY, 'sparse')
    err = np.nanmax(np.abs(grid - z))
    assert err < 0.01, f"Değer hatası: {err}"
    return f"maks_hata={err:.2e}"


def _t2_nan_region():
    vX, vY = _make_grid_axes()
    # Sadece sol yarıya nokta koy
    half = len(vX) // 2
    vX_sub = vX[:half]
    mX, mY = np.meshgrid(vX_sub, vY[:len(vY)])
    pts = np.vstack([mX.ravel(), mY.ravel(), np.ones(mX.size)])
    grid = points2grid(pts, vX, vY, 'sparse')
    # Sağ yarı NaN olmalı
    right_nan = np.isnan(grid[:, half:]).all()
    assert right_nan, "Boş bölge NaN değil"
    return "sağ yarı NaN ✓"


def _t2_oob():
    vX = np.arange(0.0, 100.0, 10.0)
    vY = np.arange(90.0, -1.0, -10.0)
    # Sınır dışı + sınır içi noktalar
    pts = np.array([
        [50.0, 999.0, 50.0],   # x içinde, y dışında
        [50.0, 50.0,  1.0],    # tamamen içinde
        [-100.0, 50.0, 2.0],   # x dışında
    ]).T
    grid = points2grid(pts, vX, vY, 'sparse')
    valid_count = np.sum(~np.isnan(grid))
    assert valid_count == 1, f"Beklenmedik dolu hücre sayısı: {valid_count}"
    return f"dolu_hücre={valid_count}"


def _t2_interp():
    vX = np.linspace(0, 90, 10)
    vY = np.linspace(90, 0, 10)
    mX, mY = np.meshgrid(vX, vY)
    z = mX * 0.1 + mY * 0.05
    pts = np.vstack([mX.ravel(), mY.ravel(), z.ravel()])
    grid = points2grid(pts, vX, vY, 'interp')
    assert grid.shape == (10, 10)
    return f"{grid.shape}"


# ===========================================================================
# TEST 3 — compute_normals
# ===========================================================================
def test_compute_normals():
    section("TEST 3 · compute_normals")

    run_test("düz yüzey — dikey normal", _t3_flat)
    run_test("normal çıktı boyutu", _t3_shape)
    run_test("normalize edilmiş — norm ≈ 1", _t3_unit)
    run_test("NaN doldurma açık", _t3_nan_fill)
    run_test("eğimli yüzey — normal yönü", _t3_slope)


def _make_flat_grid(h=20, w=25, dxy=10.0):
    x = np.arange(w) * dxy
    y = np.arange(h) * dxy
    mX, mY = np.meshgrid(x, y)
    mZ = np.zeros_like(mX)
    return mX, mY, mZ


def _t3_flat():
    mX, mY, mZ = _make_flat_grid()
    nrm = compute_normals(mX, mY, mZ, interp=False)
    # Düz yüzey → normal (0, 0, 1)
    assert nrm.shape[1] == 3
    err = np.max(np.abs(nrm[:, 2] - 1.0))
    assert err < 1e-6, f"z-bileşen hatası: {err}"
    return f"nz≈1 hata={err:.1e}"


def _t3_shape():
    mX, mY, mZ = _make_flat_grid(h=15, w=20)
    nrm = compute_normals(mX, mY, mZ)
    assert nrm.shape == (15 * 20, 3)
    return f"{nrm.shape}"


def _t3_unit():
    mX, mY, mZ = _make_flat_grid()
    mZ = np.sin(mX / 50) * np.cos(mY / 50) * 10
    nrm = compute_normals(mX, mY, mZ)
    norms = np.linalg.norm(nrm, axis=1)
    err = np.max(np.abs(norms - 1.0))
    assert err < 1e-6, f"Normalizasyon hatası: {err}"
    return f"maks_norm_hata={err:.1e}"


def _t3_nan_fill():
    mX, mY, mZ = _make_flat_grid()
    mZ[5, 5] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nrm = compute_normals(mX, mY, mZ, interp=True)
    # NaN çıkmamalı (doldurulmuş olmalı)
    nan_count = np.sum(np.isnan(nrm))
    assert nan_count == 0, f"Normal'de {nan_count} NaN kaldı"
    return "NaN'sız normal ✓"


def _t3_slope():
    """x yönünde 45° eğim → ny bileşeni 0, nx ≠ 0."""
    x = np.arange(20) * 10.0
    y = np.arange(15) * 10.0
    mX, mY = np.meshgrid(x, y)
    mZ = mX.copy()  # z = x → 45° eğim
    nrm = compute_normals(mX, mY, mZ, interp=False)
    # nx çoğunlukla negatif olmalı (eğim +x yönünde)
    mean_nx = nrm[:, 0].mean()
    assert mean_nx < 0, f"Beklenen nx<0, alınan {mean_nx:.3f}"
    return f"mean_nx={mean_nx:.3f}"


# ===========================================================================
# TEST 4 — geo_sample_points
# ===========================================================================
def test_geo_sample_points():
    section("TEST 4 · geo_sample_points")

    run_test("boyut kontrolü (D<N)", _t4_shape_col)
    run_test("boyut kontrolü (N<D, transpozlu)", _t4_shape_row)
    run_test("tekrarsız indeksler", _t4_unique)
    run_test("n_pts > N durumu (tümü seç)", _t4_over)
    run_test("indeksler içerik ile uyumlu", _t4_consistency)


rng = np.random.default_rng(0)


def _t4_shape_col():
    pts = rng.random((3, 5000))
    sampled, idx = geo_sample_points(pts, 500)
    assert sampled.shape == (3, 500), f"Beklenen (3,500) alınan {sampled.shape}"
    assert idx.shape == (500,)
    return f"{sampled.shape}"


def _t4_shape_row():
    pts = rng.random((5000, 3))  # N>D → transpozlanır
    sampled, idx = geo_sample_points(pts, 200)
    assert sampled.shape == (200, 3), f"Beklenen (200,3) alınan {sampled.shape}"
    return f"{sampled.shape}"


def _t4_unique():
    pts = rng.random((3, 10000))
    _, idx = geo_sample_points(pts, 1000)
    assert len(np.unique(idx)) == 1000, "Tekrarlayan indeks var"
    return "tekrar yok ✓"


def _t4_over():
    pts = rng.random((3, 50))
    sampled, idx = geo_sample_points(pts, 200)
    assert sampled.shape[1] == 50, "Tüm noktalar seçilmeli"
    return f"seçilen={sampled.shape[1]}"


def _t4_consistency():
    pts = rng.random((4, 1000))
    sampled, idx = geo_sample_points(pts, 100)
    # Seçilen noktalar orijinaldeki indekslerle uyuşmalı
    err = np.max(np.abs(sampled - pts[:, idx]))
    assert err == 0.0, f"İçerik uyumsuzluğu: {err}"
    return "içerik uyumlu ✓"


# ===========================================================================
# TEST 5 — transform_using_solver_var ileri-geri
# ===========================================================================
def test_transform():
    section("TEST 5 · transform_using_solver_var")

    run_test("ileri-geri dönüşüm tutarlılığı", _t5_roundtrip)
    run_test("sıfır dönüşüm → noktalar değişmez", _t5_identity)
    run_test("sadece öteleme", _t5_translation_only)
    run_test("sadece döndürme", _t5_rotation_only)


def _make_solver_info(v_test, active_mask, v0=None, delta=None, pts=None):
    if v0 is None:
        v0 = np.array([0., 0., 0., 0., 0., 0., 1., 1., 1., 1.])
    if delta is None:
        delta = np.array([5., 5., 5., 100., 100., 100., 0., 0., 0., 0.])
    vIdx = np.where(active_mask)[0]
    mBnd = np.vstack([v0[active_mask] - delta[active_mask],
                      v0[active_mask] + delta[active_mask]])
    if pts is None:
        rng2 = np.random.default_rng(7)
        pts = np.vstack([rng2.random((3, 30)) * 500, np.ones((1, 30))])
    vC = pts[:3].mean(axis=1)
    return {
        'scale_bounds':    mBnd,
        'rotation_center': vC,
        'variables_index': vIdx,
        'variables':       v_test,
        'direction':       'forward',
    }, pts


def _t5_roundtrip():
    active = np.array([True, True, True, True, True, True, False, False, False, False])
    v_test = np.array([0.6, 0.4, 0.55, 0.7, 0.3, 0.8])
    info_fwd, pts = _make_solver_info(v_test, active)
    info_inv = dict(info_fwd); info_inv['direction'] = 'inverse'
    pts_fwd = transform_using_solver_var(pts.copy(), info_fwd)
    pts_back = transform_using_solver_var(pts_fwd.copy(), info_inv)
    err = np.max(np.abs(pts_back - pts))
    assert err < 1e-5, f"İleri-geri hata: {err:.2e}"
    return f"maks_hata={err:.2e}"


def _t5_identity():
    active = np.array([True, True, True, True, True, True, False, False, False, False])
    # Tüm değişkenler orta noktada → sıfır dönüşüm
    v_mid = np.full(6, 0.5)
    info, pts = _make_solver_info(v_mid, active)
    pts_t = transform_using_solver_var(pts.copy(), info)
    err = np.max(np.abs(pts_t - pts))
    assert err < 1e-6, f"Sıfır dönüşüm hatası: {err:.2e}"
    return f"maks_hata={err:.2e}"


def _t5_translation_only():
    """Sadece tz aktif, 50 m öteleme."""
    v0 = np.array([0., 0., 0., 0., 0., 0., 1., 1., 1., 1.])
    delta = np.array([0., 0., 0., 0., 0., 50., 0., 0., 0., 0.])
    active = delta > 0
    vIdx = np.where(active)[0]
    mBnd = np.vstack([v0[active] - delta[active], v0[active] + delta[active]])
    rng2 = np.random.default_rng(9)
    pts = np.vstack([rng2.random((3, 20)) * 200, np.ones((1, 20))])
    info = {
        'scale_bounds':    mBnd,
        'rotation_center': pts[:3].mean(axis=1),
        'variables_index': vIdx,
        'variables':       np.array([1.0]),   # üst sınır → +50 m
        'direction':       'forward',
    }
    pts_t = transform_using_solver_var(pts.copy(), info)
    dz = pts_t[2] - pts[2]
    assert np.allclose(dz, 50.0, atol=1e-4), f"Beklenen dz=50, alınan {dz.mean():.3f}"
    return f"dz={dz.mean():.2f} m"


def _t5_rotation_only():
    """rz=90° döndürme: x→-y, y→x."""
    v0 = np.array([0., 0., 0., 0., 0., 0., 1., 1., 1., 1.])
    delta = np.array([0., 0., 90., 0., 0., 0., 0., 0., 0., 0.])
    active = delta > 0
    vIdx = np.where(active)[0]
    mBnd = np.vstack([v0[active] - delta[active], v0[active] + delta[active]])
    # Merkez orijin, basit nokta
    pts = np.array([[100., 0., 0., 1.],
                    [0.,   0., 0., 1.]]).T   # shape (4, 2)
    info = {
        'scale_bounds':    mBnd,
        'rotation_center': np.zeros(3),
        'variables_index': vIdx,
        'variables':       np.array([1.0]),   # +90°
        'direction':       'forward',
    }
    pts_t = transform_using_solver_var(pts.copy(), info)
    # [100,0,0] → ~ [0,100,0]
    assert abs(pts_t[0, 0]) < 1.0, f"Beklenen x≈0, alınan {pts_t[0,0]:.3f}"
    assert abs(pts_t[1, 0] - 100.0) < 1.0, f"Beklenen y≈100, alınan {pts_t[1,0]:.3f}"
    return f"döndürme ✓  x={pts_t[0,0]:.2f} y={pts_t[1,0]:.2f}"


# ===========================================================================
# TEST 6 — optimize_dem
# ===========================================================================
def test_optimize_dem():
    section("TEST 6 · optimize_dem")

    run_test("optimize_dem yakınsama — RMSE < 5 m", _t6_converge)
    run_test("optimize_dem çıktı anahtarları mevcut", _t6_keys)
    run_test("optimize_dem sıfır dönüşümde RMSE düşük", _t6_zero)


def _make_dem_pair(rng_seed=42, grid_size=30, noise=0.0, offset_z=0.0,
                   rot_deg=0.0):
    """Referans DEM ve hareketli nokta bulutu üretir."""
    rng2 = np.random.default_rng(rng_seed)
    nx = ny = grid_size
    vX = np.linspace(500000, 500000 + (nx - 1) * 90, nx)
    vY = np.linspace(4500000 + (ny - 1) * 90, 4500000, ny)
    mX, mY = np.meshgrid(vX, vY)

    dem_ref = (np.sin((mX - 500000) / 500) * 20 +
               np.cos((mY - 4500000) / 500) * 15 + 200.0)
    dem_ref += rng2.normal(0, noise, dem_ref.shape)

    # Nokta bulutu: ızgara noktaları + z kayması
    pts_z = dem_ref.ravel() + offset_z
    pts = np.vstack([mX.ravel(), mY.ravel(), pts_z,
                     np.ones(mX.size)])
    return pts, dem_ref, np.zeros(dem_ref.shape, bool), vX, vY


def _t6_converge():
    pts, dem_ref, mask, vX, vY = _make_dem_pair(offset_z=3.0)
    opt = {
        'rotation':     [1.0, 1.0, 1.0],
        'translation':  [0., 0., 10.],
        'scale':        [float('nan')] * 3,
        'globalScale':  0.,
        'maxIterations': 100,
        'polySurf':     False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    rmse = sOut['verticalRMSE']
    assert rmse < 5.0, f"RMSE çok yüksek: {rmse:.2f} m"
    return f"RMSE={rmse:.3f} m"


def _t6_keys():
    pts, dem_ref, mask, vX, vY = _make_dem_pair()
    opt = {
        'rotation': [1., 1., 1.], 'translation': [0., 0., 5.],
        'scale': [float('nan')] * 3, 'globalScale': 0.,
        'maxIterations': 30, 'polySurf': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    required = {'scale_bounds', 'rotation_center', 'variables_index',
                'variables', 'poly_surf', 'direction', 'verticalRMSE'}
    missing = required - set(sOut.keys())
    assert not missing, f"Eksik anahtarlar: {missing}"
    return "tüm anahtarlar mevcut ✓"


def _t6_zero():
    """Offset=0 → başlangıç RMSE zaten düşük."""
    pts, dem_ref, mask, vX, vY = _make_dem_pair(offset_z=0.0)
    opt = {
        'rotation': [0.5, 0.5, 0.5], 'translation': [0., 0., 5.],
        'scale': [float('nan')] * 3, 'globalScale': 0.,
        'maxIterations': 50, 'polySurf': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    rmse = sOut['verticalRMSE']
    assert rmse < 2.0, f"Sıfır offset'te RMSE yüksek: {rmse:.2f} m"
    return f"RMSE={rmse:.3f} m"


# ===========================================================================
# TEST 7 — align_dem (ICP)
# ===========================================================================
def test_align_dem():
    section("TEST 7 · align_dem (ICP)")

    if not HAS_OPEN3D:
        print("  [ATLANDI] open3d kurulu değil — align_dem ICP testi atlandı")
        results.append(("align_dem ICP", None, "atlandı — open3d yok"))
        return

    run_test("align_dem çıktı matrisi (4,4)", _t7_shape)
    run_test("align_dem saf öteleme kurtarma", _t7_translation)


def _t7_shape():
    pts, dem_ref, mask, vX, vY = _make_dem_pair()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = align_dem(pts, dem_ref, mask, vX, vY)
    assert T.shape == (4, 4), f"Beklenen (4,4) alınan {T.shape}"
    return f"{T.shape}"


def _make_dem_pair():  # noqa: F811 — içeride aynı imza
    # test 6'nın _make_dem_pair'ini yeniden kullan
    return _make_dem_pair_impl()


def _make_dem_pair_impl(grid_size=40, offset_z=0.0):
    rng2 = np.random.default_rng(0)
    nx = ny = grid_size
    vX = np.linspace(500000, 500000 + (nx - 1) * 90, nx)
    vY = np.linspace(4500000 + (ny - 1) * 90, 4500000, ny)
    mX, mY = np.meshgrid(vX, vY)
    dem_ref = np.sin((mX - 500000) / 400) * 30 + np.cos((mY - 4500000) / 400) * 20 + 300.
    pts_z = dem_ref.ravel() + offset_z
    pts = np.vstack([mX.ravel(), mY.ravel(), pts_z, np.ones(mX.size)])
    return pts, dem_ref, np.zeros(dem_ref.shape, bool), vX, vY


# TEST 6 fonksiyonlarının kullandığı _make_dem_pair'i düzelt
_make_dem_pair_for_t6 = lambda **kw: _make_dem_pair_orig(**kw)  # noqa: E731


def _make_dem_pair_orig(rng_seed=42, grid_size=30, noise=0.0, offset_z=0.0,
                        rot_deg=0.0):
    rng2 = np.random.default_rng(rng_seed)
    nx = ny = grid_size
    vX = np.linspace(500000, 500000 + (nx - 1) * 90, nx)
    vY = np.linspace(4500000 + (ny - 1) * 90, 4500000, ny)
    mX, mY = np.meshgrid(vX, vY)
    dem_ref = (np.sin((mX - 500000) / 500) * 20 +
               np.cos((mY - 4500000) / 500) * 15 + 200.0)
    dem_ref += rng2.normal(0, noise, dem_ref.shape)
    pts_z = dem_ref.ravel() + offset_z
    pts = np.vstack([mX.ravel(), mY.ravel(), pts_z, np.ones(mX.size)])
    return pts, dem_ref, np.zeros(dem_ref.shape, bool), vX, vY


# test 6 fonksiyonlarını güncelle
def _t6_converge():  # noqa: F811
    pts, dem_ref, mask, vX, vY = _make_dem_pair_orig(offset_z=3.0)
    opt = {
        'rotation':     [1.0, 1.0, 1.0],
        'translation':  [0., 0., 10.],
        'scale':        [float('nan')] * 3,
        'globalScale':  0.,
        'maxIterations': 100,
        'polySurf':     False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    rmse = sOut['verticalRMSE']
    assert rmse < 5.0, f"RMSE çok yüksek: {rmse:.2f} m"
    return f"RMSE={rmse:.3f} m"


def _t6_keys():  # noqa: F811
    pts, dem_ref, mask, vX, vY = _make_dem_pair_orig()
    opt = {
        'rotation': [1., 1., 1.], 'translation': [0., 0., 5.],
        'scale': [float('nan')] * 3, 'globalScale': 0.,
        'maxIterations': 30, 'polySurf': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    required = {'scale_bounds', 'rotation_center', 'variables_index',
                'variables', 'poly_surf', 'direction', 'verticalRMSE'}
    missing = required - set(sOut.keys())
    assert not missing, f"Eksik anahtarlar: {missing}"
    return "tüm anahtarlar mevcut ✓"


def _t6_zero():  # noqa: F811
    pts, dem_ref, mask, vX, vY = _make_dem_pair_orig(offset_z=0.0)
    opt = {
        'rotation': [0.5, 0.5, 0.5], 'translation': [0., 0., 5.],
        'scale': [float('nan')] * 3, 'globalScale': 0.,
        'maxIterations': 50, 'polySurf': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sOut = optimize_dem(pts, dem_ref, mask, vX, vY, opt)
    rmse = sOut['verticalRMSE']
    assert rmse < 2.0, f"Sıfır offset'te RMSE yüksek: {rmse:.2f} m"
    return f"RMSE={rmse:.3f} m"


def _t7_shape():  # noqa: F811
    pts, dem_ref, mask, vX, vY = _make_dem_pair_impl()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = align_dem(pts, dem_ref, mask, vX, vY)
    assert T.shape == (4, 4), f"Beklenen (4,4) alınan {T.shape}"
    return f"{T.shape}"


def _t7_translation():
    rng2 = np.random.default_rng(5)
    pts, dem_ref, mask, vX, vY = _make_dem_pair_impl(offset_z=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = align_dem(pts, dem_ref, mask, vX, vY)
    assert T.shape == (4, 4)
    # Dönüşüm matrisinin diyagonali 1'e yakın olmalı (küçük dönüşüm)
    diag_err = np.max(np.abs(T[:3, :3] - np.eye(3)))
    assert diag_err < 0.5, f"Döndürme bileşeni beklenenden büyük: {diag_err:.3f}"
    return f"T_diag_err={diag_err:.3f}"


# ===========================================================================
# TEST 8 — geo_opti_trans uçtan uca
# ===========================================================================
def test_geo_opti_trans():
    section("TEST 8 · geo_opti_trans (uçtan uca)")
    run_test("sahte DEM ile boru hattı çalışır", _t8_pipeline)
    run_test("dönüşüm matrisi (4,4) ve çıktı anahtarları", _t8_output_format)


def _fake_get_ref_dem(bounds, path):
    """Gerçek GeoTIFF olmadan test için sahte DEM üretir."""
    lon_min, lat_min = bounds[0]
    lon_max, lat_max = bounds[1]
    n = 20
    vLon = np.linspace(lon_min, lon_max, n)
    vLat = np.linspace(lat_max, lat_min, n)
    mLon, mLat = np.meshgrid(vLon, vLat)
    dem = np.sin(mLon * 10) * 20 + np.cos(mLat * 10) * 15 + 300.
    return dem, vLon, vLat


def _make_utm_pts(n=2000, zone=36, hemi='N', seed=1):
    rng2 = np.random.default_rng(seed)
    easting  = 600000. + rng2.random(n) * 5000
    northing = 4400000. + rng2.random(n) * 5000
    z        = 300. + rng2.random(n) * 50
    return np.vstack([easting, northing, z, np.ones(n)])


def _t8_pipeline():
    pts = _make_utm_pts()
    opt = {
        'rotation':     [5., 5., 5.],
        'translation':  [0., 0., 50.],
        'scale':        [float('nan')] * 3,
        'globalScale':  0.,
        'maxIterations': 50,
        'polySurf':     False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mT, sOut = geo_opti_trans(
            pts, "fake_dem.tif", None,
            zone=36, hemisphere='N',
            opt=opt,
            get_ref_dem_fn=_fake_get_ref_dem,
        )
    assert mT.shape == (4, 4)
    assert 'verticalRMSE' in sOut
    return f"RMSE={sOut['verticalRMSE']:.2f} m"


def _t8_output_format():
    pts = _make_utm_pts(n=1000, seed=2)
    opt = {
        'rotation': [2., 2., 2.], 'translation': [0., 0., 20.],
        'scale': [float('nan')] * 3, 'globalScale': 0.,
        'maxIterations': 30, 'polySurf': False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mT, sOut = geo_opti_trans(
            pts, "fake_dem.tif", None,
            zone=36, hemisphere='N',
            opt=opt,
            get_ref_dem_fn=_fake_get_ref_dem,
        )
    assert mT.shape == (4, 4), f"mT.shape={mT.shape}"
    required_out = {'scale_bounds', 'rotation_center', 'variables_index',
                    'variables', 'direction', 'verticalRMSE'}
    missing = required_out - set(sOut.keys())
    assert not missing, f"Eksik çıktı anahtarları: {missing}"
    return "format ✓"


# ===========================================================================
# ANA ÇALIŞTIRIC
# ===========================================================================
# TEST 9 — curvature_correction (ölçekli Horn varsayılanı)
# ===========================================================================
def _utm_cloud(n=200, spread=20000., seed=11, zone=36, hemi='N'):
    r = np.random.default_rng(seed)
    E = 600000. + (r.random(n) - 0.5) * spread
    N = 4400000. + (r.random(n) - 0.5) * spread
    Z = 1000. + r.random(n) * 300
    return np.vstack([E, N, Z, np.ones(n)]), zone, hemi


def test_curvature_correction_scaled():
    section("TEST 9 · curvature_correction (varsayılan: ölçekli absor)")
    run_test("forward → inverse gidiş-dönüş < 1 mm", _t9_roundtrip)
    run_test("varsayılan fit ölçeği UTM ızgara ölçeğine yakın", _t9_scale)
    run_test("z düzeltmesi 20 km sahnede metre mertebesinde", _t9_dz)
    run_test("sonlu olmayan noktalar NaN kalır", _t9_nan)


def _t9_roundtrip():
    pts, zone, hemi = _utm_cloud()
    fwd, mT = curvature_correction(pts, zone, hemi, 'forward')
    back, _ = curvature_correction(fwd, zone, hemi, 'inverse',
                                   transform_matrix=mT)
    err = np.max(np.abs(back[:3] - pts[:3]))
    assert err < 1e-3, f"gidiş-dönüş hatası {err:.2e} m"
    return f"err={err:.1e} m"


def _t9_scale():
    pts, zone, hemi = _utm_cloud()
    _, mT = curvature_correction(pts, zone, hemi, 'forward')
    scale = np.cbrt(np.linalg.det(mT[:3, :3]))
    assert 0.998 < scale < 1.002, f"ölçek {scale:.6f} beklenen aralıkta değil"
    assert abs(scale - 1.0) > 1e-6, "ölçek tam 1: rijit fit kullanılmış olabilir"
    return f"scale={scale:.6f}"


def _t9_dz():
    pts, zone, hemi = _utm_cloud()
    fwd, _ = curvature_correction(pts, zone, hemi, 'forward')
    dz = fwd[2] - pts[2]
    spread = float(np.ptp(dz))
    assert 0.5 < spread < 60.0, f"dz yayılımı {spread:.2f} m beklenmedik"
    return f"ptp(dz)={spread:.2f} m"


def _t9_nan():
    pts, zone, hemi = _utm_cloud(n=50)
    pts[:, 3] = np.nan
    fwd, mT = curvature_correction(pts, zone, hemi, 'forward')
    assert np.all(np.isnan(fwd[:, 3])), "NaN nokta NaN kalmadı"
    assert np.all(np.isfinite(np.delete(fwd, 3, axis=1))), "sonlu nokta bozuldu"
    assert np.all(np.isfinite(mT)), "dönüşüm matrisi NaN içeriyor"
    return "ok"


# ===========================================================================
# TEST 10 — geo_apply_trans
# ===========================================================================
def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s_ = np.cos(a), np.sin(a)
    if axis == 'z':
        return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.]])
    return np.array([[c, 0, s_], [0, 1., 0], [-s_, 0, c]])      # 'y'


def _sim(scale, R, t):
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = t
    return T


def _identity_solver_output():
    """transform_using_solver_var altında kimlik dönüşümü veren çıktı."""
    return {
        'scale_bounds':    np.array([[-100., -100., -100.],
                                     [100., 100., 100.]]),
        'rotation_center': np.zeros(3),
        'variables_index': np.array([3, 4, 5]),
        'variables':       np.array([0.5, 0.5, 0.5]),
        'poly_surf':       None,
        'direction':       'forward',
        'verticalRMSE':    0.0,
    }


def _geo_info(M, align=None):
    return {'Initial': {
        'Triangulated2WorldTransform': {'trans': M, 'zone': 36, 'hemi': 'N'},
        'AlignmentOutput': np.eye(4) if align is None else align,
        'OptimizationOutput': _identity_solver_output(),
    }}


_M_LOCAL2UTM = _sim(2.5, _rot('z', 30.),
                    np.array([600000., 4400000., 800.]))


def _single_window(n=400, seed=5, align=None):
    r = np.random.default_rng(seed)
    loc = np.vstack([r.random(n) * 4000, r.random(n) * 4000,
                     r.random(n) * 300, np.ones(n)])
    return {'TriangulatedPoints': loc,
            'GeorefInfo': _geo_info(_M_LOCAL2UTM, align)}


def test_geo_apply_trans():
    section("TEST 10 · geo_apply_trans")
    run_test("tek pencere: çıktı (4,N) ve anahtarlar", _t10_single)
    run_test("tek pencere: yatay konum UTM'ye ~yakın, z eğrilik kadar kayar",
             _t10_geometry)
    run_test("AlignmentOutput 3x4 ve 4x4 aynı sonucu verir", _t10_align_shapes)
    run_test("çoklu pencere: ikinci pencere aynı yere iner", _t10_two_windows)
    run_test("başarısız bölge atlanır, hepsi başarısızsa hata", _t10_failures)
    run_test("geo_init_trans GCP dönüşümünü ölçekli ister", _t10_init_scale)


def _t10_single():
    w = _single_window()
    out = geo_apply_trans([w], None, 0)
    pts = w['TriangulatedPointsGeoref']
    assert out[0] is w
    assert pts.shape == (4, 400), pts.shape
    assert np.all(np.isfinite(pts)), "sonlu olmayan çıktı"
    init = w['GeorefInfo']['Initial']
    assert init['WindowTransform'] == 'none'
    assert init['Triangulated2WorldTransform']['curvature'].shape == (4, 4)
    assert w['RegionID'] == 1 and w['WindowID'] == 1
    return "ok"


def _t10_geometry():
    w = _single_window()
    flat = _M_LOCAL2UTM @ w['TriangulatedPoints']
    geo_apply_trans([w], None, 0)
    pts = w['TriangulatedPointsGeoref']
    dxy = np.max(np.abs(pts[:2] - flat[:2]))
    dz_ptp = float(np.ptp(pts[2] - flat[2]))
    assert dxy < 5.0, f"yatay kayma {dxy:.2f} m çok büyük"
    assert 0.0 < dz_ptp < 30.0, f"z eğrilik yayılımı {dz_ptp:.2f} m"
    return f"max|dxy|={dxy:.2f} m, ptp(dz)={dz_ptp:.2f} m"


def _t10_align_shapes():
    a = _single_window(align=np.eye(4))
    b = _single_window(align=np.eye(4)[:3])
    geo_apply_trans([a], None, 0)
    geo_apply_trans([b], None, 0)
    err = np.max(np.abs(a['TriangulatedPointsGeoref']
                        - b['TriangulatedPointsGeoref']))
    assert err < 1e-9, f"3x4 / 4x4 farkı {err:.2e}"
    return f"err={err:.1e}"


def _t10_two_windows():
    r = np.random.default_rng(9)
    n = 300
    X = np.vstack([r.random(n) * 40 - 20, r.random(n) * 40 - 20,
                   50 + r.random(n) * 30, np.ones(n)])           # A çerçevesi
    K = np.array([[1000., 0, 500], [0, 1000., 0 + 500], [0, 0, 1]])
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([np.eye(3), np.array([[-5.], [0.], [0.]])])

    def project(P):
        x = K @ P @ X
        return x / x[2:3]

    x1, x2 = project(P1), project(P2)
    Tb = _sim(0.8, _rot('y', 20.), np.array([7., -3., 11.]))     # B çerçevesi

    geo = _geo_info(_sim(2.5, _rot('z', 30.),
                         np.array([600000., 4400000., 800.])))
    a_l = {'TriangulatedPoints': X, 'ImagePoints': x1, 'PoseMatrix': P1,
           'IntrinsicMatrix': K, 'RegionID': 1, 'GeorefInfo': geo}
    a_r = {'ImagePoints': x2, 'PoseMatrix': P2, 'IntrinsicMatrix': K}
    b_l = {'TriangulatedPoints': Tb @ X, 'ImagePoints': x1, 'RegionID': 1}
    b_r = {'ImagePoints': x2}

    geo_apply_trans([a_l, b_l], [a_r, b_r], 0)
    out_a = a_l['TriangulatedPointsGeoref']
    out_b = b_l['TriangulatedPointsGeoref']
    err = np.max(np.abs(out_a - out_b))
    assert err < 1e-3, f"A ve B aynı noktalara inmedi: {err:.3e} m"
    mTi = b_l['GeorefInfo']['Initial']['WindowTransform']
    assert isinstance(mTi, np.ndarray) and mTi.shape == (4, 4)
    inv_err = np.max(np.abs(mTi @ Tb - np.eye(4)))
    assert inv_err < 1e-6, f"pencere dönüşümü Tb^-1 değil: {inv_err:.2e}"
    return f"err={err:.1e} m, inv_err={inv_err:.1e}"


def _t10_failures():
    ok_win = _single_window()
    bad_win = {'RegionID': 2}            # TriangulatedPoints yok → KeyError
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        geo_apply_trans([ok_win, bad_win], None, 0)
    assert 'TriangulatedPointsGeoref' in ok_win, "başarılı bölge yazılmadı"
    assert 'TriangulatedPointsGeoref' not in bad_win
    assert any("Bölge 2" in str(c.message) for c in caught), "uyarı yok"

    only_bad = _single_window()
    del only_bad['TriangulatedPoints']
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            geo_apply_trans([only_bad], None, 0)
    except RuntimeError:
        return "ok"
    raise AssertionError("hepsi başarısızken RuntimeError beklenirdi")


class _StopAfterAbsor(Exception):
    pass


def _t10_init_scale():
    r = np.random.default_rng(2)
    loc = r.random((3, 6)) * 1000
    world = np.vstack([30.5 + r.random(6) * 0.1, 39.8 + r.random(6) * 0.1,
                       900 + r.random(6) * 50])
    win = {'TriangulatedPoints': np.vstack([loc, np.ones((1, 6))]),
           'GeorefInfo': {'Initial': {'GroundControlPoints': {
               'Triangulated': loc, 'World': world}}}}
    seen = {}

    def recorder(src, dst, **kw):
        seen.update(kw)
        raise _StopAfterAbsor()

    try:
        geo_init_trans(win, None, None, False, None, recorder)
    except _StopAfterAbsor:
        pass
    assert seen.get('do_scale') is True, \
        f"absor_fn do_scale=True ile çağrılmadı: {seen}"
    return "do_scale=True"



# ===========================================================================
# TEST 11 — geo_get_ref_dem (referans DEM yükleyici)
# ===========================================================================
def _terrain_ll(lon, lat):
    return 1000. + 150. * np.sin(np.asarray(lon) * 40.) \
        + 100. * np.cos(np.asarray(lat) * 45.)


def _write_tif(path, west, north, nx, ny, res, data=None,
               crs="EPSG:4326", nodata=-9999.0):
    import rasterio
    from rasterio.transform import from_origin
    vx = west + res * (np.arange(nx) + 0.5)
    vy = north - res * (np.arange(ny) + 0.5)
    if data is None:
        mx, my = np.meshgrid(vx, vy)
        data = _terrain_ll(mx, my)
    with rasterio.open(path, 'w', driver='GTiff', height=ny, width=nx,
                       count=1, dtype='float32', crs=crs, nodata=nodata,
                       transform=from_origin(west, north, res, res)) as ds:
        ds.write(np.asarray(data, dtype='float32'), 1)
    return path


def test_geo_get_ref_dem():
    section("TEST 11 · geo_get_ref_dem")
    run_test("pencere + 10% tampon, değerler piksel merkezleriyle uyumlu",
             _t11_region)
    run_test("nodata ve >9000 / <-500 değerleri NaN olur", _t11_masks)
    run_test("coğrafi olmayan CRS reddedilir", _t11_crs)
    run_test("örtüşme yok → hata, kısmi → uyarı, az → hata", _t11_coverage)
    run_test("geo_opti_trans gerçek GeoTIFF ile uçtan uca", _t11_end_to_end)


_WIN_REF = np.array([[30.52, 39.82], [30.58, 39.88]])


def _t11_region():
    with tempfile.TemporaryDirectory() as d:
        f = _write_tif(Path(d) / "ref.tif", 30.4, 40.0, 300, 300, 0.001)
        dem, v_lon, v_lat = geo_get_ref_dem(_WIN_REF, f)
    assert dem.shape == (len(v_lat), len(v_lon)), dem.shape
    assert np.all(np.diff(v_lon) > 0) and np.all(np.diff(v_lat) < 0)
    buf = 0.06 * 0.10
    assert abs(v_lon[0] - (30.52 - buf)) <= 0.0011, v_lon[0]
    assert abs(v_lon[-1] - (30.58 + buf)) <= 0.0011, v_lon[-1]
    assert abs(v_lat[0] - (39.88 + buf)) <= 0.0011, v_lat[0]
    assert abs(v_lat[-1] - (39.82 - buf)) <= 0.0011, v_lat[-1]
    mx, my = np.meshgrid(v_lon, v_lat)
    err = np.max(np.abs(dem - _terrain_ll(mx, my)))
    assert err < 1e-2, f"DEM piksel konumlarıyla uyuşmuyor: {err:.3e}"
    return f"{dem.shape}, err={err:.1e}"


def _t11_masks():
    ny = nx = 20
    data = np.full((ny, nx), 500.)
    data[3, 3] = -9999.0      # nodata
    data[5, 7] = 9500.0       # >9000
    data[9, 2] = -600.0       # <-500
    data[12, 12] = 0.0        # deniz seviyesi: GEÇERLİ
    with tempfile.TemporaryDirectory() as d:
        f = _write_tif(Path(d) / "m.tif", 10.0, 50.0, nx, ny, 0.01, data=data)
        win = np.array([[10.0, 49.8], [10.2, 50.0]])
        dem, _, _ = geo_get_ref_dem(win, f, buffer_pct=0)
    nan_idx = {tuple(i) for i in np.argwhere(np.isnan(dem))}
    assert {(3, 3), (5, 7), (9, 2)} <= nan_idx, f"maskelenmeyenler var: {nan_idx}"
    assert not np.isnan(dem[12, 12]) and dem[12, 12] == 0.0, "0 m maskelenmemeli"
    return f"{len(nan_idx)} NaN"


def _t11_crs():
    with tempfile.TemporaryDirectory() as d:
        f = _write_tif(Path(d) / "utm.tif", 600000., 4400000., 100, 100, 30.,
                       crs="EPSG:32636")
        try:
            geo_get_ref_dem(_WIN_REF, f)
        except ValueError as e:
            assert "coğrafi" in str(e), str(e)
            return "ValueError"
    raise AssertionError("UTM CRS'li DEM reddedilmedi")


def _t11_coverage():
    with tempfile.TemporaryDirectory() as d:
        f = _write_tif(Path(d) / "ref.tif", 30.4, 40.0, 300, 300, 0.001)
        far = np.array([[35.0, 39.8], [35.1, 39.9]])
        try:
            geo_get_ref_dem(far, f)
            raise AssertionError("örtüşmeyen pencere hata vermedi")
        except ValueError as e:
            assert "örtüşmüyor" in str(e), str(e)

        part = np.array([[30.64, 39.82], [30.72, 39.88]])      # ~%75 örtüşme
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            geo_get_ref_dem(part, f)
        assert any("kapsıyor" in str(c.message) for c in caught), "uyarı yok"

        low = np.array([[30.64, 39.82], [30.80, 39.88]])       # ~%37 örtüşme
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                geo_get_ref_dem(low, f)
            raise AssertionError("düşük kapsama hata vermedi")
        except ValueError as e:
            assert "kapsıyor" in str(e), str(e)
    return "ok"


def _t11_end_to_end():
    # Zone 36N sahnesi; DEM, sahneyle aynı arazi fonksiyonundan üretilir
    e, n = np.meshgrid(600000. + np.arange(0, 6000, 25.),
                       4400000. + np.arange(0, 6000, 25.))
    utm = np.column_stack([e.ravel(), n.ravel()])
    ll = utm2ll(np.column_stack([utm, np.zeros(len(utm))]), 36, 'N')
    z = _terrain_ll(ll[:, 0], ll[:, 1])
    pts = np.vstack([utm.T, z, np.ones(len(z))])

    opt = {'rotation': [5., 5., 5.], 'translation': [0., 0., 50.],
           'scale': [float('nan')] * 3, 'globalScale': 0.,
           'maxIterations': 50, 'polySurf': False}

    with tempfile.TemporaryDirectory() as d:
        lon0, lat0 = ll[:, 0].min() - 0.05, ll[:, 1].max() + 0.05
        data = _terrain_ll(*np.meshgrid(
            lon0 + 0.001 * (np.arange(300) + .5),
            lat0 - 0.001 * (np.arange(300) + .5)))
        data[100:103, 100:103] = -9999.0                 # birkaç nodata hücresi
        f = _write_tif(Path(d) / "ref.tif", lon0, lat0, 300, 300, 0.001,
                       data=data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mT, sOut = geo_opti_trans(pts, str(f), None, zone=36,
                                      hemisphere='N', opt=opt,
                                      get_ref_dem_fn=geo_get_ref_dem)
    rmse = sOut['verticalRMSE']
    assert mT.shape == (4, 4)
    assert np.isfinite(rmse) and rmse < 5.0, f"dikey RMSE {rmse:.2f} m"
    return f"RMSE={rmse:.2f} m"



# ===========================================================================
# TEST 12 — kararsız arazi maskesi (shapefile)
# ===========================================================================
def test_unstable_mask():
    section("TEST 12 · kararsız arazi maskesi (shp_path)")
    run_test("prepare_unstable_mask: içeride True, dışarıda False, genişletilmiş",
             _t12_mask_geometry)
    run_test("bozuk DEM bölgesi maskelenince hizalama düzelir", _t12_end_to_end)
    run_test("örtüşmeyen maske uyarı verir", _t12_empty_mask_warns)


def _skip_without_pyshp(name):
    try:
        import shapefile  # noqa: F401
        return False
    except ImportError:
        results.append((name, None, "atlandı — pyshp yok"))
        return True


def _write_poly_shp(path, ring_ll):
    import shapefile
    ring = [list(p) for p in ring_ll]
    # pyshp: dış halka saat yönünde olmalı
    area2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                in zip(ring[:-1], ring[1:]))
    if area2 > 0:
        ring = ring[::-1]
    with shapefile.Writer(str(path)) as w:
        w.field('id', 'N')
        w.poly([ring])
        w.record(1)


def _t12_mask_geometry():
    if _skip_without_pyshp("prepare_unstable_mask"):
        return "atlandı"
    # ~90-110 m'lik referans piksel (SRTM/Copernicus 3 arc-sec'e yakın)
    v_lon = 33.9 + 0.001 * np.arange(400)
    v_lat = 40.1 - 0.001 * np.arange(400)
    m_lon, m_lat = np.meshgrid(v_lon, v_lat)
    pts_ref_utm, _, _ = ll2utm(np.column_stack([m_lon.ravel(), m_lat.ravel()]),
                               36, 'N')
    v_x = np.arange(pts_ref_utm[:, 0].min(), pts_ref_utm[:, 0].max() + 90, 90.)
    v_y = np.arange(pts_ref_utm[:, 1].max(), pts_ref_utm[:, 1].min() - 90, -90.)

    c_lon, c_lat, half = 34.11, 39.91, 0.03
    ring = [(c_lon - half, c_lat - half), (c_lon + half, c_lat - half),
            (c_lon + half, c_lat + half), (c_lon - half, c_lat + half),
            (c_lon - half, c_lat - half)]

    def cell(lon, lat):
        u, _, _ = ll2utm(np.array([[lon, lat]]), 36, 'N')
        return (int(round((v_y[0] - u[0, 1]) / 90.)),
                int(round((u[0, 0] - v_x[0]) / 90.)))

    with tempfile.TemporaryDirectory() as d:
        shp = Path(d) / "mask.shp"
        _write_poly_shp(shp, ring)
        mask = prepare_unstable_mask(str(shp), v_lon, v_lat, pts_ref_utm,
                                     v_x, v_y)

    assert mask.shape == (len(v_y), len(v_x)) and mask.dtype == bool
    assert mask[cell(c_lon, c_lat)], "poligon merkezi maskelenmedi"
    # Poligon doğu kenarının ~85 m dışı: 3 hücrelik (270 m) genişletme içinde kalmalı
    assert mask[cell(c_lon + half + 0.0010, c_lat)], "genişletme uygulanmadı"
    # ~700 m dışı: maske dışı
    assert not mask[cell(c_lon + half + 0.0083, c_lat)], "maske çok genişledi"
    assert not mask[cell(33.95, 39.75)], "uzak nokta maskelendi"
    return f"{int(mask.sum())} hücre"


def _t12_empty_mask_warns():
    if _skip_without_pyshp("boş maske uyarısı"):
        return "atlandı"
    v_lon = 33.9 + 0.01 * np.arange(20)
    v_lat = 40.1 - 0.01 * np.arange(20)
    m_lon, m_lat = np.meshgrid(v_lon, v_lat)
    pts_ref_utm, _, _ = ll2utm(np.column_stack([m_lon.ravel(), m_lat.ravel()]),
                               36, 'N')
    v_x = np.arange(pts_ref_utm[:, 0].min(), pts_ref_utm[:, 0].max() + 90, 90.)
    v_y = np.arange(pts_ref_utm[:, 1].max(), pts_ref_utm[:, 1].min() - 90, -90.)
    far = [(10., 10.), (10.1, 10.), (10.1, 10.1), (10., 10.1), (10., 10.)]
    with tempfile.TemporaryDirectory() as d:
        shp = Path(d) / "far.shp"
        _write_poly_shp(shp, far)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mask = prepare_unstable_mask(str(shp), v_lon, v_lat, pts_ref_utm,
                                         v_x, v_y)
    assert not mask.any()
    assert any("örtüşmüyor" in str(c.message) for c in caught), "uyarı yok"
    return "uyarı verildi"


def _t12_end_to_end():
    if _skip_without_pyshp("geo_opti_trans maske"):
        return "atlandı"
    e, n = np.meshgrid(600000. + np.arange(0, 6000, 25.),
                       4400000. + np.arange(0, 6000, 25.))
    utm = np.column_stack([e.ravel(), n.ravel()])
    ll = utm2ll(np.column_stack([utm, np.zeros(len(utm))]), 36, 'N')
    pts = np.vstack([utm.T, _terrain_ll(ll[:, 0], ll[:, 1]), np.ones(len(utm))])

    # Bozulacak bölge: sahnenin yaklaşık %17'si (UTM dikdörtgeni → lon/lat halkası)
    corners_utm = np.array([[601000., 4401000., 0.], [603500., 4401000., 0.],
                            [603500., 4403500., 0.], [601000., 4403500., 0.],
                            [601000., 4401000., 0.]])
    ring = [tuple(p[:2]) for p in utm2ll(corners_utm, 36, 'N')]

    opt = {'rotation': [5., 5., 5.], 'translation': [0., 0., 50.],
           'scale': [float('nan')] * 3, 'globalScale': 0.,
           'maxIterations': 50, 'polySurf': False}

    with tempfile.TemporaryDirectory() as d:
        lon0, lat0 = ll[:, 0].min() - 0.05, ll[:, 1].max() + 0.05
        vx = lon0 + 0.001 * (np.arange(300) + .5)
        vy = lat0 - 0.001 * (np.arange(300) + .5)
        mx, my = np.meshgrid(vx, vy)
        data = _terrain_ll(mx, my)
        inside = (mx > min(r[0] for r in ring)) & (mx < max(r[0] for r in ring)) \
            & (my > min(r[1] for r in ring)) & (my < max(r[1] for r in ring))
        data[inside] += 300.0                    # kararsız arazi: +300 m
        tif = _write_tif(Path(d) / "ref.tif", lon0, lat0, 300, 300, 0.001,
                         data=data)
        shp = Path(d) / "mask.shp"
        _write_poly_shp(shp, ring)

        out = {}
        for tag, shp_arg in (("maskesiz", None), ("maskeli", str(shp))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, s_out = geo_opti_trans(pts, str(tif), shp_arg, zone=36,
                                          hemisphere='N', opt=opt,
                                          get_ref_dem_fn=geo_get_ref_dem)
            out[tag] = s_out['verticalRMSE']

    assert out["maskeli"] < 5.0, f"maskeli RMSE {out['maskeli']:.2f} m"
    assert out["maskesiz"] > 3 * out["maskeli"], \
        f"maske etkisiz: maskesiz={out['maskesiz']:.2f}, maskeli={out['maskeli']:.2f}"
    return f"RMSE maskesiz={out['maskesiz']:.1f} m → maskeli={out['maskeli']:.2f} m"



# ===========================================================================
def main():
    print("\n" + "=" * 60)
    print("  GEOREF ENTEGRASYON TESTİ")
    print("  geo_optimize.py")
    print("=" * 60)

    test_ll2utm_roundtrip()
    test_points2grid()
    test_compute_normals()
    test_geo_sample_points()
    test_transform()
    test_optimize_dem()
    test_align_dem()
    test_geo_opti_trans()
    test_curvature_correction_scaled()
    test_geo_apply_trans()
    test_geo_get_ref_dem()
    test_unstable_mask()

    # ---------------------------------------------------------------------------
    # Özet
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  ÖZET")
    print("=" * 60)

    skipped = [r for r in results if r[1] is None]
    passed  = [r for r in results if r[1] is True]
    failed  = [r for r in results if r[1] is False]

    for name, ok, msg in results:
        if ok is None:
            mark = "⊘ ATLANDI"
        elif ok:
            mark = "✓ BASARILI"
        else:
            mark = "✗ BASARISIZ"
        print(f"  {mark:<14} {name}")
        if not ok and ok is not None:
            short = msg.split('\n')[0][:80]
            print(f"               → {short}")

    total = len(passed) + len(failed)
    print(f"\n  Toplam: {total} test  |  "
          f"{len(passed)} başarılı  |  "
          f"{len(failed)} başarısız  |  "
          f"{len(skipped)} atlandı")

    if failed:
        print("\n  [BAŞARISIZ TESTLER]")
        for name, _, msg in failed:
            print(f"    • {name}")
        sys.exit(1)
    else:
        print("\n  Tüm testler geçti ✓")
        sys.exit(0)


if __name__ == '__main__':
    main()
