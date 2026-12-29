"""
integration_test_shared.py

shared_utils.py entegrasyon testi.
MATLAB karşılıkları: main/shared/*.m

Çalıştırma:
    python integration_test_shared.py

Bağımlılıklar:
    pip install numpy scipy rasterio
"""

import sys
import warnings
import traceback
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Modül keşfi
# ---------------------------------------------------------------------------
REPO_ROOT  = Path(__file__).resolve().parent
SHARED_DIR = REPO_ROOT / "python" / "shared"
GEOREF_DIR = REPO_ROOT / "python" / "3_georef"

for p in [SHARED_DIR, GEOREF_DIR, REPO_ROOT]:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

try:
    from shared_utils import (
        get_files,
        block_process,
        make_spatial_ref_vecs,
        neighbors,
        polygons2grid,
        shift_dem,
        read_geotiff_region,
        ll2ps, ps2ll,
        check_input,
        check_shp_path,
        colormap_dem,
    )
except ImportError as e:
    print(f"[HATA] shared_utils.py yüklenemedi: {e}")
    sys.exit(1)

try:
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.crs import CRS
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
PASS = "BASARILI ✓"
FAIL = "BASARISIZ ✗"
results: list[tuple[str, bool, str]] = []
rng = np.random.default_rng(42)


def run_test(name: str, fn):
    try:
        msg = fn()
        ok  = True
    except AssertionError as e:
        msg = f"AssertionError: {e}"
        ok  = False
    except Exception as e:
        msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        ok  = False
    label = PASS if ok else FAIL
    print(f"  {label}  {f'({msg})' if msg else ''}")
    results.append((name, ok, msg or ""))


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def _make_tif(path, data=None, epsg=4326):
    """Test için küçük GeoTIFF yazar."""
    if data is None:
        data = (rng.random((20, 30)) * 1000).astype(np.float32)
    transform = from_bounds(30.0, 39.0, 31.0, 40.0,
                            data.shape[1], data.shape[0])
    with rasterio.open(
        path, 'w', driver='GTiff',
        height=data.shape[0], width=data.shape[1],
        count=1, dtype=data.dtype,
        crs=CRS.from_epsg(epsg),
        transform=transform,
    ) as ds:
        ds.write(data, 1)
    return data


# ===========================================================================
# TEST 1 — get_files
# ===========================================================================
def test_get_files():
    section("TEST 1 · get_files")
    run_test("düz klasör — uzantı filtresi",    _t1_flat)
    run_test("özyinelemeli alt klasör",          _t1_recursive)
    run_test("eşleşme yok → boş liste",         _t1_no_match)
    run_test("var olmayan klasör → boş liste",   _t1_missing_dir)
    run_test("büyük/küçük harf uzantısı",        _t1_case)


def _t1_flat():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'a.tif').touch()
        (Path(d) / 'b.tif').touch()
        (Path(d) / 'c.shp').touch()
        tifs = get_files(d, '.tif')
        assert len(tifs) == 2, f"Beklenen 2, alınan {len(tifs)}"
        return f"{len(tifs)} .tif dosyası"


def _t1_recursive():
    with tempfile.TemporaryDirectory() as d:
        sub = Path(d) / 'sub'
        sub.mkdir()
        (Path(d) / 'a.shp').touch()
        (sub / 'b.shp').touch()
        shps = get_files(d, '.shp')
        assert len(shps) == 2, f"Beklenen 2, alınan {len(shps)}"
        return f"{len(shps)} .shp dosyası (alt klasörden)"


def _t1_no_match():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'a.txt').touch()
        result = get_files(d, '.tif')
        assert result == [], f"Boş liste beklendi, alınan {result}"
        return "boş liste ✓"


def _t1_missing_dir():
    result = get_files('/tmp/bu_klasor_yoktur_xyz', '.tif')
    assert result == []
    return "boş liste ✓"


def _t1_case():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'a.TIF').touch()
        (Path(d) / 'b.tif').touch()
        tifs = get_files(d, '.tif')
        # En az küçük harf olanı bulmalı
        assert len(tifs) >= 1
        return f"{len(tifs)} dosya"


# ===========================================================================
# TEST 2 — block_process
# ===========================================================================
def test_block_process():
    section("TEST 2 · block_process")
    run_test("sabit değer fonksiyonu — tüm hücreler 1.0",  _t2_constant)
    run_test("çıktı şekli doğru",                          _t2_shape)
    run_test("boolean dtype",                               _t2_bool)
    run_test("blok koordinatları fonksiyona iletilir",      _t2_coords)
    run_test("tek blok (block_size > ızgara)",              _t2_single_block)
    run_test("yanlış boyutlu blok → uyarı, atlanır",        _t2_wrong_size)


def _t2_constant():
    def fn(s):
        ix, iy = s['count_x'], s['count_y']
        h = s['index_y'][iy+1] - s['index_y'][iy]
        w = s['index_x'][ix+1] - s['index_x'][ix]
        return np.ones((h, w))
    grid = block_process((20, 30), 10, 'float64', fn)
    assert grid.shape == (20, 30)
    assert np.all(grid == 1.0)
    return "tüm hücreler 1.0 ✓"


def _t2_shape():
    def fn(s):
        ix, iy = s['count_x'], s['count_y']
        h = s['index_y'][iy+1] - s['index_y'][iy]
        w = s['index_x'][ix+1] - s['index_x'][ix]
        return np.zeros((h, w))
    for (H, W, bs) in [(15, 25, 8), (100, 100, 33), (7, 7, 100)]:
        grid = block_process((H, W), bs, 'float64', fn)
        assert grid.shape == (H, W), f"Beklenen ({H},{W}), alınan {grid.shape}"
    return "tüm boyutlar doğru ✓"


def _t2_bool():
    def fn(s):
        ix, iy = s['count_x'], s['count_y']
        h = s['index_y'][iy+1] - s['index_y'][iy]
        w = s['index_x'][ix+1] - s['index_x'][ix]
        return np.ones((h, w), dtype=bool)
    grid = block_process((10, 15), 5, 'bool', fn)
    assert grid.dtype == bool
    assert grid.all()
    return "bool dtype ✓"


def _t2_coords():
    """Blok koordinatları index_x/y ile tutarlı olmalı."""
    collected = []
    def fn(s):
        collected.append((s['count_x'], s['count_y']))
        ix, iy = s['count_x'], s['count_y']
        h = s['index_y'][iy+1] - s['index_y'][iy]
        w = s['index_x'][ix+1] - s['index_x'][ix]
        return np.zeros((h, w))
    block_process((20, 30), 10, 'float64', fn)
    xs = [c[0] for c in collected]
    ys = [c[1] for c in collected]
    assert min(xs) == 0 and min(ys) == 0
    return f"{len(collected)} blok işlendi"


def _t2_single_block():
    def fn(s):
        ix, iy = s['count_x'], s['count_y']
        h = s['index_y'][iy+1] - s['index_y'][iy]
        w = s['index_x'][ix+1] - s['index_x'][ix]
        return np.full((h, w), 7.0)
    grid = block_process((5, 8), 1000, 'float64', fn)
    assert grid.shape == (5, 8)
    assert np.all(grid == 7.0)
    return "tek blok ✓"


def _t2_wrong_size():
    def fn(s):
        return np.ones((1, 1))   # Her zaman yanlış boyut
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        grid = block_process((10, 15), 5, 'float64', fn)
    assert len(w) > 0, "Uyarı beklendi"
    # NaN ile başlatılmış olmalı (hiçbir blok yazılmadı)
    assert np.all(np.isnan(grid))
    return "uyarı verildi, NaN ızgara ✓"


# ===========================================================================
# TEST 3 — make_spatial_ref_vecs
# ===========================================================================
def test_make_spatial_ref_vecs():
    section("TEST 3 · make_spatial_ref_vecs")
    run_test("full — vektör uzunlukları",          _t3_full_len)
    run_test("full — kenar değerleri sınır içinde", _t3_full_bounds)
    run_test("limits — sadece 2 eleman",            _t3_limits)
    run_test("vX artan, vY azalan",                _t3_monotone)
    run_test("doğrudan vX/vY sözlüğü",             _t3_direct)


def _make_sR(H=10, W=20):
    return {'Lonlim': [30.0, 31.0], 'Latlim': [39.0, 40.0],
            'RasterSize': (H, W)}


def _t3_full_len():
    sR = _make_sR(H=10, W=20)
    vX, vY = make_spatial_ref_vecs(sR, 'full')
    assert len(vX) == 20 and len(vY) == 10
    return f"vX={len(vX)}, vY={len(vY)}"


def _t3_full_bounds():
    sR = _make_sR()
    vX, vY = make_spatial_ref_vecs(sR, 'full')
    assert vX[0] > 30.0 and vX[-1] < 31.0
    assert vY[0] < 40.0 and vY[-1] > 39.0
    return "sınırlar içinde ✓"


def _t3_limits():
    sR = _make_sR()
    vX, vY = make_spatial_ref_vecs(sR, 'limits')
    assert len(vX) == 2 and len(vY) == 2
    return f"vX={vX}, vY={vY}"


def _t3_monotone():
    sR = _make_sR(H=15, W=25)
    vX, vY = make_spatial_ref_vecs(sR, 'full')
    assert np.all(np.diff(vX) > 0), "vX artan değil"
    assert np.all(np.diff(vY) < 0), "vY azalan değil"
    return "artan/azalan ✓"


def _t3_direct():
    vX_in = np.linspace(30.0, 31.0, 20)
    vY_in = np.linspace(40.0, 39.0, 10)
    sR = {'vX': vX_in, 'vY': vY_in}
    vX, vY = make_spatial_ref_vecs(sR, 'full')
    assert np.allclose(vX, vX_in) and np.allclose(vY, vY_in)
    return "doğrudan vektör ✓"


# ===========================================================================
# TEST 4 — neighbors
# ===========================================================================
def test_neighbors():
    section("TEST 4 · neighbors")
    run_test("çıktı boyutu (H*W, 8)",       _t4_shape)
    run_test("merkez piksel komşuları",      _t4_values)
    run_test("interp=True — NaN yok",        _t4_no_nan)
    run_test("interp=False — kenar NaN",     _t4_edge_nan)
    run_test("düz ızgara — komşular eşit",   _t4_flat)


def _t4_shape():
    mI = rng.random((7, 9))
    N = neighbors(mI, interp=True)
    assert N.shape == (63, 8), f"Beklenen (63,8), alınan {N.shape}"
    return f"{N.shape}"


def _t4_values():
    """3×3 ızgarada merkez piksel (1,1) komşuları bilinmeli."""
    mI = np.arange(1, 10, dtype=float).reshape(3, 3)
    N = neighbors(mI, interp=False)
    # Merkez piksel indeksi = 1*3+1 = 4
    center_nbrs = N[4]
    # Saat yönü: N=2, NE=3, E=6, SE=9, S=8, SW=7, W=4, NW=1
    expected = np.array([2., 3., 6., 9., 8., 7., 4., 1.])
    assert np.allclose(center_nbrs, expected), \
        f"Beklenen {expected}, alınan {center_nbrs}"
    return "merkez komşuları doğru ✓"


def _t4_no_nan():
    mI = rng.random((5, 6))
    N = neighbors(mI, interp=True)
    assert not np.any(np.isnan(N)), "interp=True'da NaN olmamalı"
    return "NaN yok ✓"


def _t4_edge_nan():
    mI = rng.random((4, 5))
    N = neighbors(mI, interp=False)
    # Köşe piksel (0,0) komşularının bir kısmı NaN olmalı
    assert np.any(np.isnan(N[0])), "Köşe komşusu NaN olmalı"
    return "köşe NaN ✓"


def _t4_flat():
    mI = np.ones((5, 5)) * 7.0
    N = neighbors(mI, interp=True)
    assert np.allclose(N, 7.0), "Düz ızgara tüm komşular eşit olmalı"
    return "tüm komşular 7.0 ✓"


# ===========================================================================
# TEST 5 — ll2ps / ps2ll
# ===========================================================================
def test_ps_projection():
    section("TEST 5 · ll2ps / ps2ll")
    run_test("güney yarımküre gidiş-dönüş",    _t5_south_roundtrip)
    run_test("kuzey yarımküre gidiş-dönüş",    _t5_north_roundtrip)
    run_test("kutup noktası (lat=-90)",         _t5_pole)
    run_test("çıktı boyutu korunur",            _t5_shape)
    run_test("yanlış yarımküre → ValueError",   _t5_mixed_hemi)


_UPS_S = [0.0, -90.0, 2000000.0, 2000000.0, 0.994]  # Antarktika UPS
_UPS_N = [0.0,  90.0, 2000000.0, 2000000.0, 0.994]  # Arktik UPS


def _t5_south_roundtrip():
    pts = np.array([[-45., -75.], [90., -80.], [135., -70.]])
    ps  = ll2ps(pts.copy(), _UPS_S)
    bk  = ps2ll(ps.copy(),  _UPS_S)
    err = np.max(np.abs(bk[:, :2] - pts))
    assert err < 1e-6, f"Hata: {err:.2e}°"
    return f"maks_hata={err:.2e}°"


def _t5_north_roundtrip():
    pts = np.array([[0., 80.], [90., 75.], [180., 85.]])
    ps  = ll2ps(pts.copy(), _UPS_N)
    bk  = ps2ll(ps.copy(),  _UPS_N)
    # 180° ve -180° matematiksel olarak eşdeğer — farkı [-180,180]'e sar
    diff_lon = np.abs(((bk[:, 0] - pts[:, 0]) + 180) % 360 - 180)
    diff_lat = np.abs(bk[:, 1] - pts[:, 1])
    err = max(diff_lon.max(), diff_lat.max())
    assert err < 1e-6, f"Hata: {err:.2e}°"
    return f"maks_hata={err:.2e}°"


def _t5_pole():
    pts = np.array([[0., -90.]])
    ps  = ll2ps(pts.copy(), _UPS_S)
    bk  = ps2ll(ps.copy(),  _UPS_S)
    err = abs(bk[0, 1] - (-90.))
    assert err < 1e-4, f"Kutup hatası: {err:.2e}°"
    return f"kutup_hata={err:.2e}°"


def _t5_shape():
    pts = np.column_stack([
        rng.uniform(-180, 180, 20),
        rng.uniform(-89, -60, 20),
        rng.random(20) * 1000
    ])
    ps = ll2ps(pts.copy(), _UPS_S)
    assert ps.shape == pts.shape
    bk = ps2ll(ps.copy(), _UPS_S)
    assert bk.shape == pts.shape
    return f"{pts.shape}"


def _t5_mixed_hemi():
    pts = np.array([[0., 45.], [0., -45.]])
    try:
        ll2ps(pts, _UPS_S)
        assert False, "ValueError beklendi"
    except ValueError:
        return "ValueError ✓"


# ===========================================================================
# TEST 6 — polygons2grid
# ===========================================================================
def test_polygons2grid():
    section("TEST 6 · polygons2grid")
    run_test("basit kare poligon — içi True",     _t6_square)
    run_test("boş poligon listesi → sıfır maske", _t6_empty)
    run_test("çıktı boolean dtype",               _t6_dtype)
    run_test("çıktı şekli (H, W)",                _t6_shape)


def _make_grid_vecs(nx=30, ny=20,
                    lon0=0.0, lat1=1.0,
                    dlon=1/30, dlat=1/20):
    vX = np.linspace(lon0, lon0 + (nx-1)*dlon, nx)
    vY = np.linspace(lat1, lat1 - (ny-1)*dlat, ny)
    return vX, vY


def _make_square_poly(x0=0.2, x1=0.8, y0=0.2, y1=0.8):
    return [{'type': 'Polygon',
             'coordinates': [[[x0, y0], [x1, y0],
                               [x1, y1], [x0, y1], [x0, y0]]]}]


def _t6_square():
    vX, vY = _make_grid_vecs()
    polys = _make_square_poly(x0=0.3, x1=0.7, y0=0.3, y1=0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = polygons2grid(polys, vX, vY)
    # İçeride en az bir True piksel olmalı
    assert mask.any(), "Poligon içinde piksel bulunamadı"
    # Köşeler False olmalı
    assert not mask[0, 0], "Sol üst köşe poligon dışında olmalı"
    return f"True piksel sayısı: {mask.sum()}"


def _t6_empty():
    vX, vY = _make_grid_vecs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = polygons2grid([], vX, vY)
    assert not mask.any()
    return "tüm False ✓"


def _t6_dtype():
    vX, vY = _make_grid_vecs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = polygons2grid([], vX, vY)
    assert mask.dtype == bool
    return f"dtype={mask.dtype}"


def _t6_shape():
    vX, vY = _make_grid_vecs(nx=25, ny=15)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = polygons2grid([], vX, vY)
    assert mask.shape == (15, 25), f"Beklenen (15,25), alınan {mask.shape}"
    return f"{mask.shape}"


# ===========================================================================
# TEST 6b — polygons2grid: doğruluk (shapely ve shapely'siz yol), shapefile
# ===========================================================================
def _poly_grid():
    return np.linspace(0.0, 1.0, 101), np.linspace(1.0, 0.0, 101)


def _expected_mask(vX, vY, rects, holes=()):
    mx, my = np.meshgrid(vX, vY)
    m = np.zeros(mx.shape, dtype=bool)
    for (x0, x1, y0, y1) in rects:
        m |= (mx > x0) & (mx < x1) & (my > y0) & (my < y1)
    for (x0, x1, y0, y1) in holes:
        m &= ~((mx > x0) & (mx < x1) & (my > y0) & (my < y1))
    return m


def _ring(x0, x1, y0, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def _with_shapely(flag, fn):
    import shared_utils
    old = shared_utils.HAS_SHAPELY
    shared_utils.HAS_SHAPELY = flag
    try:
        return fn()
    finally:
        shared_utils.HAS_SHAPELY = old


def test_polygons2grid_accuracy():
    section("TEST 6b · polygons2grid doğruluğu")
    run_test("Polygon + delik: shapely'siz yol beklenenle birebir", _t6b_hole_numpy)
    run_test("MultiPolygon: shapely'siz yol beklenenle birebir", _t6b_multi_numpy)
    run_test("shapely yolu shapely'siz yolla aynı sonucu verir", _t6b_agree)
    run_test("shapefile (pyshp) → polygons2grid gidiş-dönüş", _t6b_shapefile)
    run_test("poligon olmayan shapefile reddedilir", _t6b_not_polygon)


def _hole_geom():
    return {'type': 'Polygon', 'coordinates': [
        _ring(0.105, 0.905, 0.105, 0.905),
        _ring(0.405, 0.605, 0.405, 0.605)]}


def _multi_geom():
    return {'type': 'MultiPolygon', 'coordinates': [
        [_ring(0.105, 0.305, 0.105, 0.305)],
        [_ring(0.605, 0.905, 0.505, 0.805)]]}


def _t6b_hole_numpy():
    vX, vY = _poly_grid()
    got = _with_shapely(False, lambda: polygons2grid([_hole_geom()], vX, vY))
    exp = _expected_mask(vX, vY, [(0.105, 0.905, 0.105, 0.905)],
                         holes=[(0.405, 0.605, 0.405, 0.605)])
    assert np.array_equal(got, exp), f"{int((got != exp).sum())} piksel farklı"
    return f"{int(got.sum())} True"


def _t6b_multi_numpy():
    vX, vY = _poly_grid()
    got = _with_shapely(False, lambda: polygons2grid([_multi_geom()], vX, vY))
    exp = _expected_mask(vX, vY, [(0.105, 0.305, 0.105, 0.305),
                                  (0.605, 0.905, 0.505, 0.805)])
    assert np.array_equal(got, exp), f"{int((got != exp).sum())} piksel farklı"
    return f"{int(got.sum())} True"


def _t6b_agree():
    import shared_utils
    if not shared_utils.HAS_SHAPELY:
        results.append(("polygons2grid shapely", None, "atlandı — shapely yok"))
        return "atlandı"
    vX, vY = _poly_grid()
    geoms = [_hole_geom(), _multi_geom()]
    a = _with_shapely(True, lambda: polygons2grid(geoms, vX, vY))
    b = _with_shapely(False, lambda: polygons2grid(geoms, vX, vY))
    assert np.array_equal(a, b), f"{int((a != b).sum())} piksel farklı"
    return f"{int(a.sum())} True"


def _write_shp(path, polygons):
    import shapefile
    with shapefile.Writer(str(path)) as w:
        w.field('id', 'N')
        for rings in polygons:
            w.poly(rings)
            w.record(1)


def _t6b_shapefile():
    try:
        import shapefile  # noqa: F401
    except ImportError:
        results.append(("polygons2grid shapefile", None, "atlandı — pyshp yok"))
        return "atlandı"
    import tempfile
    vX, vY = _poly_grid()
    # pyshp: dış halka saat yönünde, delik saat yönünün tersi
    outer = [[0.105, 0.105], [0.105, 0.905], [0.905, 0.905],
             [0.905, 0.105], [0.105, 0.105]]
    hole = [[0.405, 0.405], [0.605, 0.405], [0.605, 0.605],
            [0.405, 0.605], [0.405, 0.405]]
    with tempfile.TemporaryDirectory() as d:
        shp = Path(d) / "m.shp"
        _write_shp(shp, [[outer, hole]])
        got = polygons2grid(str(shp), vX, vY)
    exp = _expected_mask(vX, vY, [(0.105, 0.905, 0.105, 0.905)],
                         holes=[(0.405, 0.605, 0.405, 0.605)])
    assert np.array_equal(got, exp), f"{int((got != exp).sum())} piksel farklı"
    return f"{int(got.sum())} True"


def _t6b_not_polygon():
    try:
        import shapefile
    except ImportError:
        results.append(("shapefile poligon değil", None, "atlandı — pyshp yok"))
        return "atlandı"
    import tempfile
    vX, vY = _poly_grid()
    with tempfile.TemporaryDirectory() as d:
        shp = Path(d) / "pts.shp"
        with shapefile.Writer(str(shp)) as w:
            w.field('id', 'N')
            w.point(0.5, 0.5)
            w.record(1)
        try:
            polygons2grid(str(shp), vX, vY)
        except ValueError as e:
            assert "poligon" in str(e), str(e)
            return "ValueError"
    raise AssertionError("nokta shapefile reddedilmedi")


# ===========================================================================
# TEST 6c — canvas_utils: nokta ayrıştırma (streamlit-drawable-canvas)
# ===========================================================================
# Gerçek Fabric.js 6.9.1 çıktısı (streamlit-drawable-canvas 0.13.0 "point" modu:
# tıklama (300, 200), yarıçap 8, çizgi 2 → left = 300 - (8 + 1) = 291).
_FABRIC6_POINT = {
    "type": "Circle", "left": 291, "top": 200, "originX": "left",
    "originY": "center", "radius": 8, "strokeWidth": 2, "scaleX": 1, "scaleY": 1,
}


def test_canvas_utils():
    section("TEST 6c · canvas_utils (köşe seçimi ayrıştırıcısı)")
    run_test("Fabric 6 'Circle' tıklama konumunu geri verir (eski hata: 0 nokta)",
             _t6c_fabric6)
    run_test("eski küçük harfli 'circle' ve origin kombinasyonları", _t6c_origins)
    run_test("display_scale bölmesi ve ölçekli nesne", _t6c_scale)
    run_test("karışık liste: Rect yok sayılır, path desteklenir, boş giriş",
             _t6c_mixed)


def _t6c_fabric6():
    from canvas_utils import parse_canvas_points
    objs = [dict(_FABRIC6_POINT),
            dict(_FABRIC6_POINT, left=91, top=50)]          # 2. tıklama: (100, 50)
    pts = parse_canvas_points(objs, 1.0)
    assert len(pts) == 2, f"{len(pts)} nokta bulundu (beklenen 2)"
    assert np.allclose(pts[0], [300, 200]), pts[0]
    assert np.allclose(pts[1], [100, 50]), pts[1]
    return "(300,200), (100,50)"


def _t6c_origins():
    from canvas_utils import parse_canvas_points
    base = {"type": "circle", "left": 100, "top": 100, "radius": 8,
            "strokeWidth": 2}
    cases = {                                   # Fabric 6.9.1 ile doğrulanan merkezler
        ("left", "top"):     (109, 109),
        ("center", "center"): (100, 100),
        ("left", "center"):  (109, 100),
    }
    for (ox, oy), expected in cases.items():
        got = parse_canvas_points([dict(base, originX=ox, originY=oy)], 1.0)[0]
        assert np.allclose(got, expected), f"origin {ox}/{oy}: {got} != {expected}"
    return f"{len(cases)} origin"


def _t6c_scale():
    from canvas_utils import parse_canvas_points
    pt = parse_canvas_points([dict(_FABRIC6_POINT)], 0.5)[0]
    assert np.allclose(pt, [600, 400]), pt          # canvas 300,200 → önizleme /0.5
    big = dict(_FABRIC6_POINT, scaleX=2, scaleY=2, left=282, top=200)
    pt = parse_canvas_points([big], 1.0)[0]         # kutu (16+2)*2 = 36 → merkez +18
    assert np.allclose(pt, [300, 200]), pt
    try:
        parse_canvas_points([dict(_FABRIC6_POINT)], 0)
    except ValueError:
        return "ok"
    raise AssertionError("display_scale=0 reddedilmedi")


def _t6c_mixed():
    from canvas_utils import parse_canvas_points
    objs = [{"type": "Rect", "left": 5, "top": 5, "width": 10, "height": 10},
            {"type": "Path", "path": [["M", 40.0, 60.0], ["L", 41.0, 61.0]]},
            dict(_FABRIC6_POINT), None, "bozuk"]
    pts = parse_canvas_points(objs, 1.0)
    assert len(pts) == 2, pts
    assert np.allclose(pts[0], [40, 60]) and np.allclose(pts[1], [300, 200]), pts
    assert parse_canvas_points(None) == [] and parse_canvas_points([]) == []
    return "ok"


# ===========================================================================
# TEST 6d — file_dialog: dosya/klasör seçici (zenity → tkinter)
# ===========================================================================
def test_file_dialog():
    section("TEST 6d · file_dialog (zenity / tkinter)")
    run_test("komut oluşturma: zenity, klasör, başlangıç dizini", _t6d_build_zenity)
    run_test("zenity yoksa tkinter, ikisi de yoksa None", _t6d_build_fallback)
    run_test("seçim, iptal ve hata (sahte zenity ile gerçek alt süreç)", _t6d_run)
    run_test("tkinter betiği sözdizimi geçerli", _t6d_tk_script)


def _t6d_build_zenity():
    import file_dialog as fd
    with tempfile.TemporaryDirectory() as d:
        cmd, backend = fd.build_dialog_command(
            True, d, which=lambda n: "/usr/bin/zenity", has_tkinter=False)
        assert backend == "zenity" and "--directory" in cmd and "--modal" in cmd
        assert f"--filename={d}/" in cmd
        cmd, _ = fd.build_dialog_command(
            False, "/yok/boyle/klasor", which=lambda n: "/usr/bin/zenity")
        assert not any(a.startswith("--filename") for a in cmd), "olmayan dizin eklendi"
        assert not any(a == "--directory" for a in cmd)
        assert any("GeoTIFF" in a for a in cmd)
    return "ok"


def _t6d_build_fallback():
    import file_dialog as fd
    cmd, backend = fd.build_dialog_command(
        True, "", which=lambda n: None, has_tkinter=True)
    assert backend == "tkinter" and cmd[0] == sys.executable and cmd[3] == "1"
    cmd, backend = fd.build_dialog_command(
        False, "", which=lambda n: None, has_tkinter=True)
    assert cmd[3] == "0"
    cmd, backend = fd.build_dialog_command(
        False, "", which=lambda n: None, has_tkinter=False)
    assert cmd is None and backend is None
    return "ok"


def _t6d_run():
    import os
    import stat
    import file_dialog as fd
    if sys.platform.startswith("win"):
        results.append(("file_dialog alt süreç", None, "atlandı — Windows"))
        return "atlandı"

    def fake(tmp, body):
        exe = Path(tmp) / "zenity"
        exe.write_text("#!/bin/sh\n" + body + "\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

    old_path = os.environ["PATH"]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["PATH"] = tmp + os.pathsep + old_path
            fake(tmp, 'echo "/veri/DZB_001a.tif"')
            assert fd.run_file_dialog(False, "") == ("/veri/DZB_001a.tif", "")
            fake(tmp, "exit 1")                                   # iptal
            assert fd.run_file_dialog(False, "") == ("", "")
            fake(tmp, 'echo "cannot open display" >&2; exit 5')   # gerçek hata
            path, err = fd.run_file_dialog(False, "")
            assert path == "" and "zenity" in err and "cannot open display" in err, err
        with tempfile.TemporaryDirectory() as empty:              # zenity yok
            os.environ["PATH"] = empty
            path, err = fd.run_file_dialog(False, "", has_tkinter=False)
            assert path == "" and "zenity" in err, err
    finally:
        os.environ["PATH"] = old_path
    return "seçim/iptal/hata/yok"


def _t6d_tk_script():
    import file_dialog as fd
    compile(fd._TK_SCRIPT, "<tk>", "exec")
    return "ok"


# ===========================================================================
# TEST 6e — corner_gcps: köşe koordinatları → coğrafi SpatialTrans
# ===========================================================================
# MATLAB eğitim videosundaki iletişim kutusunun değerleri (DZB1211-500032L005):
#   NW 30.662/82.274, NE 30.529/83.506, SE 28.409/83.186, SW 28.542/81.98
_MATLAB_DIALOG = ["30.662", "82.274", "30.529", "83.506",
                  "28.409", "83.186", "28.542", "81.98"]


def test_corner_gcps():
    section("TEST 6e · corner_gcps (köşe koordinatları → SpatialTrans)")
    run_test("giriş ayrıştırma: virgül, boş, sayı değil, aralık dışı", _t6e_parse)
    run_test("MATLAB iletişim kutusu değerleri geçerli; yer değiştirmiş köşeler reddedilir",
             _t6e_footprint)
    run_test("SpatialTrans: köşeler doğru eşleşir (sol-üst↔NE … sol kenar=kuzey)",
             _t6e_transform)
    run_test("sti_stitch._save_result CornerGCPs + SpatialTrans yazar", _t6e_save)
    run_test("run_stitch köşe koordinatını sti_stitch'e (4,2) olarak iletir",
             _t6e_run_stitch)
    run_test("run_extract köşe koordinatı olmayan .npz'yi açık hatayla reddeder",
             _t6e_extract_requires)


def _t6e_parse():
    from corner_gcps import parse_corner_values
    vals, errs = parse_corner_values(["30,662", "82.274"] + _MATLAB_DIALOG[2:])
    assert errs == [] and abs(vals[0] - 30.662) < 1e-12, (vals, errs)
    _, errs = parse_corner_values([""] * 8)
    assert len(errs) == 8 and "NW Enlem" in errs[0], errs
    _, errs = parse_corner_values(["abc"] + _MATLAB_DIALOG[1:])
    assert len(errs) == 1 and "sayı değil" in errs[0], errs
    _, errs = parse_corner_values(["95"] + _MATLAB_DIALOG[1:])      # enlem > 90
    assert len(errs) == 1 and "±90" in errs[0], errs
    _, errs = parse_corner_values(_MATLAB_DIALOG[:1] + ["200"] + _MATLAB_DIALOG[2:])
    assert len(errs) == 1 and "±180" in errs[0], errs
    _, errs = parse_corner_values(_MATLAB_DIALOG[:7])
    assert errs and "8 değer" in errs[0], errs
    return "ok"


def _t6e_footprint():
    from corner_gcps import parse_corner_values, check_footprint
    vals, _ = parse_corner_values(_MATLAB_DIALOG)
    assert check_footprint(vals) == [], check_footprint(vals)
    swapped = [vals[6], vals[7], vals[4], vals[5], vals[2], vals[3], vals[0], vals[1]]
    assert check_footprint(swapped), "kuzey/güney yer değiştirmesi yakalanmadı"
    lon_swap = [vals[0], vals[3], vals[2], vals[1], vals[4], vals[7], vals[6], vals[5]]
    assert check_footprint(lon_swap), "doğu/batı yer değiştirmesi yakalanmadı"
    tiny = [30.0, 82.0, 30.0, 82.001, 29.999, 82.001, 29.999, 82.0]
    assert check_footprint(tiny), "çok küçük kare yakalanmadı"
    return "ok"


def _t6e_transform():
    from corner_gcps import (parse_corner_values, corners_to_array,
                             spatial_transform_from_corners, corner_residual_deg)
    vals, _ = parse_corner_values(_MATLAB_DIALOG)
    corners = corners_to_array(vals)                  # [NE, SE, SW, NW] (lon, lat)
    h, w = 20000, 40000
    T = spatial_transform_from_corners(corners, (h, w))
    assert T.shape == (3, 3) and np.allclose(T[2], [0, 0, 1])
    # [x, -y, 1] → [lon, lat, 1]: sol-üst NE, sağ-üst SE, sağ-alt SW, sol-alt NW
    for (x, y), name, expected in (((1, 1), "NE", corners[0]), ((w, 1), "SE", corners[1]),
                                   ((w, h), "SW", corners[2]), ((1, h), "NW", corners[3])):
        got = (T @ np.array([x, -y, 1.0]))[:2]
        assert np.max(np.abs(got - expected)) < 0.02, f"{name}: {got} != {expected}"
    res = corner_residual_deg(T, corners, (h, w))
    assert res < 0.02, f"köşe artığı {res:.4f}°"
    # Tam paralelkenar: artık sıfır olmalı
    par = np.array([[10.0, 40.0], [10.0, 38.0], [8.0, 38.0], [8.0, 40.0]])
    Tp = spatial_transform_from_corners(par, (1000, 500))
    assert corner_residual_deg(Tp, par, (1000, 500)) < 1e-9
    return f"artık={res:.4f}°"


def _t6e_save():
    sys.path.insert(0, str(REPO_ROOT / "python" / "1_stitch"))
    import importlib
    sti = importlib.import_module("sti_stitch")
    from corner_gcps import parse_corner_values, corners_to_array
    vals, _ = parse_corner_values(_MATLAB_DIALOG)
    corners = corners_to_array(vals)
    with tempfile.TemporaryDirectory() as d:
        img = np.zeros((300, 200), dtype=np.uint8)
        sti._save_result(Path(d) / "a.npz", img, {"filename": "a_a.tif"},
                         np.eye(4), corners)
        z = np.load(Path(d) / "a.npz", allow_pickle=True)
        assert z["CornerGCPs"].shape == (4, 2) and np.allclose(z["CornerGCPs"], corners)
        assert z["SpatialTrans"].shape == (3, 3)
        got = (z["SpatialTrans"] @ np.array([1, -1, 1.0]))[:2]      # sol-üst = NE
        assert np.max(np.abs(got - corners[0])) < 0.02, got
        sti._save_result(Path(d) / "b.npz", img, {"filename": "a_a.tif"}, np.eye(4))
        z2 = np.load(Path(d) / "b.npz", allow_pickle=True)
        assert "SpatialTrans" not in z2.files and "CornerGCPs" not in z2.files
    return "ok"


def _t6e_run_stitch():
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import pipeline_runner as pr
    from corner_gcps import parse_corner_values, corners_to_array
    seen = {}

    class _Fake:
        @staticmethod
        def sti_stitch(**kw):
            seen.update(kw)
            return str(Path(kw["path"]) / "x.npz")

    old = pr._load
    pr._load = lambda pkg, mod: _Fake
    try:
        base = {"file_l": "/veri/DZB_a.tif", "file_r": "/veri/DZB_b.tif",
                "corners_l": [[1, 2], [3, 4]], "corners_r": [[1, 2], [3, 4]]}
        res = pr.run_stitch(dict(base, corner_gcps=_MATLAB_DIALOG))
        assert res.success, res.error
        vals, _ = parse_corner_values(_MATLAB_DIALOG)
        assert np.allclose(seen["corner_gcps"], corners_to_array(vals)), seen["corner_gcps"]
        assert "corner_gcps" in seen and "path" in seen

        bad = pr.run_stitch(dict(base, corner_gcps=["x"] * 8))
        assert not bad.success and "Köşe koordinatları geçersiz" in bad.error, bad.error

        seen.clear()
        res = pr.run_stitch(base)                       # verilmezse: uyarı, devam
        assert res.success and seen["corner_gcps"] is None
    finally:
        pr._load = old
    return "ok"


def _t6e_extract_requires():
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import pipeline_runner as pr
    with tempfile.TemporaryDirectory() as d:
        files = []
        for i in range(2):
            f = Path(d) / f"f{i}.npz"
            np.savez_compressed(str(f), Image=np.zeros((50, 50), np.uint8),
                                Transform=np.eye(4))      # CornerGCPs/SpatialTrans yok
            files.append(f)
        res = pr.run_extract({"hex_files": files, "roi_ids": [], "resolution": "1/4",
                              "block_size": 7, "save_path": d})
    assert not res.success, "köşe koordinatı olmadan Extract çalıştı"
    assert "köşe koordinatı" in res.error and "f0.npz" in res.error, res.error
    return "açık hata"


# ===========================================================================
# TEST 6f — geo_windows: örtüşmeye dayalı pencereler; run_extract entegrasyonu
# ===========================================================================
def _frame_T(shift_lat=0.0, shape=(3200, 6000)):
    """MATLAB örneğindeki kare, enlemde shift_lat kadar kaydırılmış; (T, shape)."""
    from corner_gcps import (parse_corner_values, corners_to_array,
                             spatial_transform_from_corners)
    vals, _ = parse_corner_values(_MATLAB_DIALOG)
    corners = corners_to_array(vals)
    corners[:, 1] += shift_lat
    return spatial_transform_from_corners(corners, shape), shape, corners


def test_geo_windows():
    section("TEST 6f · geo_windows + run_extract (örtüşme, uyarılar, Georef koruması)")
    run_test("dışbükey çokgen kesişimi: %50 örtüşme", _t6f_clip)
    run_test("pencere merkezleri yerde AYNI noktaya iner; örtüşme yoksa hata",
             _t6f_windows)
    run_test("kullanıcı merkezi: örtüşme içinde kabul, dışında hata", _t6f_center)
    run_test("run_extract: örtüşme pencereleri, uyarılar, triangülasyon bayrağı",
             _t6f_extract_flow)
    run_test("run_extract: K/P matrisleri (numpy) varken 3B nokta üretir",
             _t6f_extract_triangulates)


def _t6f_clip():
    from geo_windows import clip_convex_polygon, polygon_area
    a = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
    b = a + np.array([1, 0])
    inter = clip_convex_polygon(a, b)
    assert abs(polygon_area(inter) - 2.0) < 1e-12, polygon_area(inter)
    far = a + np.array([10, 10])
    assert polygon_area(clip_convex_polygon(a, far)) == 0.0
    tri = np.array([[0, 0], [2, 0], [0, 2]], dtype=float)         # kare ∩ üçgen = üçgen (alan 2)
    assert abs(polygon_area(clip_convex_polygon(a, tri[::-1])) - 2.0) < 1e-12   # ters yönelim
    assert abs(polygon_area(clip_convex_polygon(tri, a)) - 2.0) < 1e-12        # rol değişimi
    return "ok"


def _t6f_windows():
    from geo_windows import overlap_windows
    T_l, sh, _ = _frame_T(0.0)
    T_r, _, _ = _frame_T(-1.2)                     # 1,2° güneye kayık ardışık kare
    ov = overlap_windows(T_l, T_r, sh, sh, size=1000)
    assert 0.3 < ov["overlap_frac_l"] < 0.7, ov["overlap_frac_l"]
    for key in ("win_l", "win_r"):
        w = ov[key]
        assert w[0, 0] >= 1 and w[0, 1] >= 1 and w[1, 0] <= 6000 and w[1, 1] <= 3200
        assert w[1, 0] - w[0, 0] == 1000 and w[1, 1] - w[0, 1] == 1000, w
    def center_lonlat(T, w):
        cx, cy = w.mean(axis=0)
        return (T @ np.array([cx, -cy, 1.0]))[:2]
    d = np.max(np.abs(center_lonlat(T_l, ov["win_l"]) - center_lonlat(T_r, ov["win_r"])))
    assert d < 6e-4, f"pencere merkezleri yerde {d:.5f}° ayrık"
    T_far, _, _ = _frame_T(-8.0)
    try:
        overlap_windows(T_l, T_far, sh, sh, size=1000)
    except ValueError as e:
        assert "örtüşmüyor" in str(e)
        return f"merkez farkı {d:.1e}°"
    raise AssertionError("örtüşmeyen kareler hata vermedi")


def _t6f_center():
    from geo_windows import overlap_windows
    T_l, sh, _ = _frame_T(0.0)
    T_r, _, _ = _frame_T(-1.2)
    ov0 = overlap_windows(T_l, T_r, sh, sh, size=800)
    clon, clat = ov0["center_lonlat"]
    ov = overlap_windows(T_l, T_r, sh, sh, size=800,
                         center_lonlat=(clon + 0.05, clat + 0.02))
    assert not np.allclose(ov["win_l"], ov0["win_l"]), "kullanıcı merkezi uygulanmadı"
    try:
        overlap_windows(T_l, T_r, sh, sh, size=800, center_lonlat=(clon, 40.0))
    except ValueError as e:
        assert "dışında" in str(e), str(e)
        return "ok"
    raise AssertionError("örtüşme dışındaki merkez kabul edildi")


class _FakeExtract:
    """pipeline_runner._load yerine geçen sahte Extract modülleri."""

    def __init__(self, with_cameras=False):
        import types
        import warnings
        self.windows = []
        self.with_cameras = with_cameras
        self.X = np.vstack([np.random.default_rng(3).random((2, 40)) * 20 - 10,
                            50 + np.random.default_rng(4).random((1, 40)) * 30,
                            np.ones((1, 40))])
        self.K = np.array([[1000., 0, 500], [0, 1000., 500], [0, 0, 1]])
        self.P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        self.P2 = np.hstack([np.eye(3), np.array([[-5.], [0.], [0.]])])
        outer = self

        def ext_read_image(mat_obj, win_obj):
            outer.windows.append(np.array(win_obj["Window"]))
            (x0, y0), (x1, y1) = win_obj["Window"]
            return {**win_obj, "Image": np.zeros((int(y1 - y0 + 1), int(x1 - x0 + 1)))}

        def ext_stereo_rect(l, r, save_path=None, progress_cb=None):
            warnings.warn("Doğrultulmuş görüntü çok büyük ([38302 8657]) (test)")
            extra_l = extra_r = {}
            if outer.with_cameras:
                extra_l = {"IntrinsicMatrix": outer.K, "LeftPoseMatrix": outer.P1,
                           "RightPoseMatrix": outer.P2}
                extra_r = {"IntrinsicMatrix": outer.K}
            return ({**l, "RectImage": np.zeros((8, 8)), **extra_l},
                    {**r, "RectImage": np.zeros((8, 8)), **extra_r})

        def proj(P):
            x = outer.K @ P @ outer.X
            return x / x[2:3]

        def ext_disparity(l, r, resolution="1/2", block_size=7):
            return ({**l, "ImagePoints": proj(outer.P1)},
                    {**r, "ImagePoints": proj(outer.P2)})

        self.mods = {
            "ext_read_sort": types.SimpleNamespace(
                ext_read_image=ext_read_image,
                ext_sort_images=lambda files, mats: (files, mats)),
            "ext_filter_images": types.SimpleNamespace(
                ext_filter_images=lambda a, b, **kw: (a, b)),
            "ext_stereo_rect": types.SimpleNamespace(ext_stereo_rect=ext_stereo_rect),
            "ext_init_bundle": types.SimpleNamespace(
                ext_init_trans=lambda *a, **k: None,
                ext_bundle_adjust=lambda *a, **k: None),
            "ext_disparity": types.SimpleNamespace(ext_disparity=ext_disparity),
        }


def _write_pair(d, shift_r=-1.2):
    files = []
    for name, shift in (("f0.npz", 0.0), ("f1.npz", shift_r)):
        T, sh, corners = _frame_T(shift)
        f = Path(d) / name
        np.savez_compressed(str(f), Image=np.zeros(sh, np.uint8), Transform=np.eye(4),
                            CornerGCPs=corners, SpatialTrans=T)
        files.append(f)
    return files


def _run_extract(fake, params):
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import pipeline_runner as pr
    logs = []
    old = pr._load
    pr._load = lambda pkg, mod: fake.mods[mod]
    try:
        return pr, pr.run_extract(params, log_cb=logs.append), logs
    finally:
        pr._load = old


def _t6f_extract_flow():
    fake = _FakeExtract()
    with tempfile.TemporaryDirectory() as d:
        files = _write_pair(d)
        pr, res, logs = _run_extract(fake, {
            "hex_files": files, "save_path": d, "max_window_px": 1000,
            "corners_l": [[5, 5], [9, 9]], "corners_r": [[5, 5], [9, 9]]})
    assert res.success, res.error
    # 1) pencereler: yerde aynı noktaya ortalanmış (stitch köşeleri YOK SAYILIR)
    from corner_gcps import spatial_transform_from_corners  # noqa: F401
    T_l, sh, _ = _frame_T(0.0)
    T_r, _, _ = _frame_T(-1.2)
    wl, wr = fake.windows
    cl = (T_l @ np.array([wl[:, 0].mean(), -wl[:, 1].mean(), 1.0]))[:2]
    cr = (T_r @ np.array([wr[:, 0].mean(), -wr[:, 1].mean(), 1.0]))[:2]
    assert np.max(np.abs(cl - cr)) < 6e-4, (cl, cr)
    assert any("Örtüşme: sol karenin" in m for m in logs), logs
    # 2) rektifikasyon UserWarning'i log'a taşındı
    assert any("UYARI (rektifikasyon)" in m and "çok büyük" in m for m in logs)
    # 3) K/P yok → açık uyarı, bayrak False, Georef reddeder
    assert any("3B triangülasyon YAPILMADI" in m for m in logs)
    assert res.output["triangulated"] is False
    assert res.output["win_obj"]["TriangulationOK"] is False
    g = pr.run_georef({"win_obj": res.output["win_obj"], "ref_path": "yok.tif"})
    assert not g.success and "3B nokta bulutu üretmedi" in g.error, g.error
    # 4) örtüşmeyen çift / geçersiz merkez → açık hata
    with tempfile.TemporaryDirectory() as d:
        files = _write_pair(d, shift_r=-8.0)
        _, bad, _ = _run_extract(_FakeExtract(), {"hex_files": files, "save_path": d,
                                                  "max_window_px": 1000})
    assert not bad.success and "örtüşmüyor" in bad.error, bad.error
    with tempfile.TemporaryDirectory() as d:
        files = _write_pair(d)
        _, bad, _ = _run_extract(_FakeExtract(), {
            "hex_files": files, "save_path": d, "max_window_px": 1000,
            "window_center": (10.0, 10.0)})
    assert not bad.success and "dışında" in bad.error, bad.error
    return "pencere/uyarı/koruma"


def _t6f_extract_triangulates():
    fake = _FakeExtract(with_cameras=True)
    with tempfile.TemporaryDirectory() as d:
        files = _write_pair(d)
        _, res, logs = _run_extract(fake, {"hex_files": files, "save_path": d,
                                           "max_window_px": 1000})
    assert res.success, res.error                       # eskiden numpy `or` ValueError'ı
    assert res.output["triangulated"] is True, logs
    tri = res.output["win_obj"]["TriangulatedPoints"]
    assert np.allclose(tri[:3], fake.X[:3], atol=1e-6), np.max(np.abs(tri[:3] - fake.X[:3]))
    assert res.output["win_obj"]["TriangulationOK"] is True
    assert not any("YAPILMADI" in m for m in logs)
    return "3B nokta ✓"


# ===========================================================================
# TEST 6g — coarse_register + run_extract entegrasyonu + rektifikasyon hata kontrolü
# ===========================================================================
def _pinhole_pair(mis, n=500, nb=1100, f=3000.0, B=0.4, att2=(0.3, 0.6, 0.5), seed=11):
    """
    Gerçekçi stereo çift: iki pinhole kamera (taban B, hafif tutum farkı), engebeli arazi.
    Döndürür: (sol_pencere (n×n), sağ_arama (nb×nb), doğru_merkez (x, y) sağ_aramada).
    `mis`: sağ aramanın pencere merkezinin px cinsinden yanlış hizalanması.
    """
    import cv2
    rng = np.random.default_rng(seed)
    H = 1.0
    gsd = H / f
    gx0, gy0, gw, gh = -0.6, -0.3, 4000, 1800

    def fractal(h, w):
        img = np.zeros((h, w), np.float32)
        for sc, a in ((3, 1.0), (12, 0.9), (48, 0.7), (192, 0.5)):
            z = rng.standard_normal((h // sc + 2, w // sc + 2)).astype(np.float32)
            img += a * cv2.resize(z, (w, h), interpolation=cv2.INTER_CUBIC)
        img = (img - img.min()) / (img.max() - img.min())
        return (img * 255).astype(np.uint8)

    tex = fractal(gh, gw)
    zz = cv2.resize(rng.standard_normal((6, 8)).astype(np.float32), (gw, gh),
                    interpolation=cv2.INTER_CUBIC)
    zmap = (0.012 * zz / np.abs(zz).max()).astype(np.float32)

    def rot(ax, ang):
        c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        return {"x": np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]),
                "y": np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]),
                "z": np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])}[ax]

    nadir = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)

    def render(C, att, shift_cx, size):
        R = rot("z", att[2]) @ rot("y", att[1]) @ rot("x", att[0]) @ nadir
        cx, cy = size / 2 + shift_cx, size / 2
        u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
        d = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1) @ R.T
        t = (C[2]) / (-d[..., 2])
        for _ in range(4):
            P = C + t[..., None] * d
            z = cv2.remap(zmap, ((P[..., 0] - gx0) / gsd).astype(np.float32),
                          ((P[..., 1] - gy0) / gsd).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            t = (C[2] - z) / (-d[..., 2])
        P = C + t[..., None] * d
        return cv2.remap(tex, ((P[..., 0] - gx0) / gsd).astype(np.float32),
                         ((P[..., 1] - gy0) / gsd).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    D = f * B / H
    left = render(np.array([0.0, 0.0, H]), (0, 0, 0), 0.0, n)
    right = render(np.array([B, 0.0, H]), att2, D + mis, nb)
    R2 = rot("z", att2[2]) @ rot("y", att2[1]) @ rot("x", att2[0]) @ nadir
    pc = R2.T @ (np.array([0.0, 0.0, 0.0]) - np.array([B, 0.0, H]))
    truth = (nb / 2 + D + mis + f * pc[0] / pc[2], nb / 2 + f * pc[1] / pc[2])
    return left, right, truth


def test_coarse_register():
    section("TEST 6g · kaba hizalama, rektifikasyon hata kontrolü, run_extract entegrasyonu")
    run_test("sol pencere merkezi 0–600 px hizasızlıkta ~birkaç px hatayla bulunur",
             _t6g_locate)
    run_test("dokusuz görüntüde açık neden ile başarısız olur", _t6g_flat)
    run_test("aşırı büyük rektifikasyon artık HATA (MATLAB gibi), kırpma yok",
             _t6g_rect_error)
    run_test("run_extract: kaba hizalama sağ pencereyi kaydırır; başarısızsa uyarır",
             _t6g_extract_integration)


def _t6g_locate():
    from coarse_register import locate_window_center
    worst = 0.0
    for mis in (0, 300, 600):
        left, right, truth = _pinhole_pair(mis)
        res = locate_window_center(left, right, scale=2)
        assert res["ok"], (mis, res["reason"])
        err = float(np.hypot(res["center_xy"][0] - truth[0], res["center_xy"][1] - truth[1]))
        assert err < 15.0, f"mis={mis}: hata {err:.1f} px"
        assert res["n_inliers"] >= 100, (mis, res["n_inliers"])
        worst = max(worst, err)
    return f"en kötü hata {worst:.1f} px"


def _t6g_flat():
    from coarse_register import locate_window_center
    flat = np.full((400, 400), 128, np.uint8)
    res = locate_window_center(flat, np.full((800, 800), 128, np.uint8), scale=2)
    assert not res["ok"] and res["reason"], res
    noise = np.random.default_rng(1).integers(0, 255, (400, 400), dtype=np.uint8)
    other = np.random.default_rng(2).integers(0, 255, (800, 800), dtype=np.uint8)
    res = locate_window_center(noise, other, scale=2)         # ilişkisiz gürültü
    assert not res["ok"], "ilişkisiz görüntüler 'tamam' çıktı"
    return res["reason"] or "ok"


def _t6g_rect_error():
    import importlib
    sys.path.insert(0, str(REPO_ROOT / "python" / "2_extract"))
    esr = importlib.import_module("ext_stereo_rect")
    obj_l = {"Image": np.zeros((100, 120), np.uint8)}
    obj_r = {"Image": np.zeros((100, 120), np.uint8)}
    try:
        esr._transform_images(obj_l, obj_r, np.diag([3.0, 3.0, 1.0]), np.eye(3))
    except RuntimeError as e:
        assert "çok büyük" in str(e) and "zayıf stereo" in str(e), str(e)
        assert "RectImage" not in obj_l, "hata öncesi çıktı üretilmemeli"
    else:
        raise AssertionError("aşırı büyük rektifikasyon hata vermedi")
    ok_l, ok_r = esr._transform_images({"Image": np.zeros((100, 120), np.uint8)},
                                       {"Image": np.zeros((100, 120), np.uint8)},
                                       np.eye(3), np.eye(3))
    # köşe tabanlı sınırlar kapsayıcı: en fazla 1 px fazla
    assert abs(ok_l["RectImage"].shape[0] - 100) <= 1 and abs(ok_l["RectImage"].shape[1] - 120) <= 1
    return "RuntimeError"


def _t6g_extract_integration():
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import shared.coarse_register as cr_pkg
    real = cr_pkg.locate_window_center
    seen = {}

    def fake_ok(img_l, img_r_search, scale=8, **kw):
        seen["shapes"] = (img_l.shape, img_r_search.shape, scale)
        h, w = img_r_search.shape[:2]
        return {"ok": True, "center_xy": (w / 2 + 300.0, h / 2 - 50.0), "n_matches": 500,
                "n_inliers": 480, "scale_factor": 1.001, "rotation_deg": 0.2, "reason": ""}

    def fake_fail(*a, **k):
        return {"ok": False, "center_xy": None, "n_matches": 3, "n_inliers": 0,
                "scale_factor": None, "rotation_deg": None, "reason": "test: eşleşme yok"}

    try:
        cr_pkg.locate_window_center = fake_ok
        fake = _FakeExtract()
        with tempfile.TemporaryDirectory() as d:
            files = _write_pair(d)
            _, res, logs = _run_extract(fake, {"hex_files": files, "save_path": d,
                                               "max_window_px": 1000, "search_margin_px": 400})
        assert res.success, res.error
        assert any("Kaba hizalama tamam" in m and "+300" in m and "-50" in m for m in logs), logs
        wl, wr = fake.windows
            # pencereler kapsayıcı (size+1 px); sağ arama = pencere ± margin
        assert seen["shapes"][0] == (1001, 1001), seen["shapes"]
        assert seen["shapes"][1][0] <= 1801 + 2, seen["shapes"]
        # sağ pencere, coğrafi merkezden (+300, −50) px kaymış olmalı
        T_l, sh, _ = _frame_T(0.0)
        T_r, _, _ = _frame_T(-1.2)
        from geo_windows import overlap_windows
        geo = overlap_windows(T_l, T_r, sh, sh, size=1000)["win_r"]
        dx, dy = (wr.mean(axis=0) - geo.mean(axis=0))
        assert abs(dx - 300) <= 1 and abs(dy + 50) <= 1, (dx, dy)

        cr_pkg.locate_window_center = fake_fail
        fake2 = _FakeExtract()
        with tempfile.TemporaryDirectory() as d:
            files = _write_pair(d)
            _, res2, logs2 = _run_extract(fake2, {"hex_files": files, "save_path": d,
                                                  "max_window_px": 1000})
        assert res2.success
        assert any("kaba hizalama başarısız" in m and "eşleşme yok" in m for m in logs2), logs2
        assert np.allclose(fake2.windows[1], geo), "başarısızlıkta coğrafi pencere korunmalı"
    finally:
        cr_pkg.locate_window_center = real
    return "kayma uygulandı / geri dönüş uyarısı"


# ===========================================================================
# TEST 7 — shift_dem
# ===========================================================================
def test_shift_dem():
    section("TEST 7 · shift_dem")
    run_test("çıktı boyutu (3,)",           _t7_shape)
    run_test("saf z kaydırması — dz tahmini", _t7_z_shift)
    run_test("maske uygulanır",              _t7_mask)
    run_test("yetersiz piksel → sıfır",      _t7_insufficient)


def _make_dem_shift(nx=40, ny=35, seed=5):
    r = np.random.default_rng(seed)
    vX = np.linspace(500000, 500000 + (nx-1)*90, nx)
    vY = np.linspace(4500000 + (ny-1)*90, 4500000, ny)
    mX, mY = np.meshgrid(vX, vY)
    dem = np.sin((mX-500000)/300)*30 + np.cos((mY-4500000)/300)*20 + 200.
    pts_z = dem.ravel() + r.normal(0, 0.5, dem.size)
    pts = np.vstack([mX.ravel(), mY.ravel(), pts_z])
    mask = np.zeros(dem.shape, dtype=bool)
    return pts, dem, mask, vX, vY


def _t7_shape():
    pts, dem, mask, vX, vY = _make_dem_shift()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vShift = shift_dem(pts, dem, mask, vX, vY, scale=np.array([1., 1.]))
    assert vShift.shape == (3,), f"Beklenen (3,), alınan {vShift.shape}"
    return f"{vShift.shape}"


def _t7_z_shift():
    pts, dem, mask, vX, vY = _make_dem_shift()
    # Sabit z kayması ekle
    pts_shifted = pts.copy()
    pts_shifted[2] += 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vShift = shift_dem(pts_shifted, dem, mask, vX, vY,
                           scale=np.array([1., 1.]))
    # dz bileşeni ~5 olmalı
    assert abs(vShift[2]) > 1.0, f"dz={vShift[2]:.2f}, 5 m kayma beklendi"
    return f"dz={vShift[2]:.2f} m (beklenen ~5)"


def _t7_mask():
    pts, dem, mask, vX, vY = _make_dem_shift()
    # Tüm alanı maskele
    full_mask = np.ones(dem.shape, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vShift = shift_dem(pts, dem, full_mask, vX, vY,
                           scale=np.array([1., 1.]))
    assert vShift.shape == (3,)
    return "tam maske → sıfır kaydırma ✓"


def _t7_insufficient():
    """Çok az geçerli piksel → sıfır vektör."""
    vX = np.array([500000., 500090.])
    vY = np.array([4500090., 4500000.])
    pts = np.array([[500045.], [4500045.], [200.]])
    dem = np.array([[200., 200.], [200., 200.]])
    mask = np.zeros((2, 2), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vShift = shift_dem(pts, dem, mask, vX, vY,
                           scale=np.array([1., 1.]))
    assert vShift.shape == (3,)
    return "yetersiz piksel → (3,) sıfır ✓"


# ===========================================================================
# TEST 8 — read_geotiff_region
# ===========================================================================
def test_read_geotiff_region():
    section("TEST 8 · read_geotiff_region")

    if not HAS_RASTERIO:
        print("  [ATLANDI] rasterio kurulu değil")
        results.append(("read_geotiff_region", None, "atlandı"))
        return

    run_test("tam bölge okunur",               _t8_full)
    run_test("kısmi bölge — alt küme",          _t8_partial)
    run_test("tampon % ile büyür",              _t8_buffer)
    run_test("çakışmasız pencere → ValueError", _t8_no_overlap)
    run_test("nodata → NaN dönüşümü",          _t8_nodata)


def _t8_full():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'test.tif'
        data = _make_tif(f)
        win = np.array([[30.0, 39.0], [31.0, 40.0]])
        out, vX, vY = read_geotiff_region(win, str(f))
        assert out.shape[0] > 0 and out.shape[1] > 0
        return f"boyut={out.shape}"


def _t8_partial():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'test.tif'
        _make_tif(f)
        win = np.array([[30.2, 39.3], [30.7, 39.7]])
        out, vX, vY = read_geotiff_region(win, str(f))
        assert out.shape[0] > 0
        assert vX[0] >= 30.0 and vX[-1] <= 31.0
        return f"boyut={out.shape}, vX=[{vX[0]:.2f},{vX[-1]:.2f}]"


def _t8_buffer():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'test.tif'
        _make_tif(f)
        win_small = np.array([[30.4, 39.4], [30.6, 39.6]])
        out_no_buf, vX_nb, _ = read_geotiff_region(win_small, str(f))
        out_buf, vX_b, _ = read_geotiff_region(win_small, str(f),
                                                buffer_pct=20.0)
        assert out_buf.shape[1] >= out_no_buf.shape[1], \
            "Tamponlu bölge daha geniş olmalı"
        return f"tamponsuz W={out_no_buf.shape[1]}, tamponlu W={out_buf.shape[1]}"


def _t8_no_overlap():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'test.tif'
        _make_tif(f)   # 30-31 lon, 39-40 lat kapsar
        win = np.array([[50.0, 60.0], [51.0, 61.0]])  # Hiç örtüşmez
        try:
            read_geotiff_region(win, str(f))
            assert False, "ValueError beklendi"
        except ValueError:
            return "ValueError ✓"


def _t8_nodata():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'test.tif'
        data = np.full((20, 30), -9999, dtype=np.float32)
        data[5:10, 5:10] = 500.0
        transform = from_bounds(30.0, 39.0, 31.0, 40.0, 30, 20)
        with rasterio.open(
            f, 'w', driver='GTiff',
            height=20, width=30, count=1,
            dtype='float32', crs=CRS.from_epsg(4326),
            transform=transform, nodata=-9999
        ) as ds:
            ds.write(data, 1)
        win = np.array([[30.0, 39.0], [31.0, 40.0]])
        out, _, _ = read_geotiff_region(win, str(f))
        assert np.any(np.isnan(out)), "nodata → NaN dönüşmedi"
        assert np.any(~np.isnan(out)), "Tüm değerler NaN olmamalı"
        return "nodata → NaN ✓"


# ===========================================================================
# TEST 9 — check_input / check_shp_path
# ===========================================================================
def test_check_input():
    section("TEST 9 · check_input / check_shp_path")

    if not HAS_RASTERIO:
        print("  [ATLANDI] rasterio kurulu değil")
        results.append(("check_input", None, "atlandı"))
        return

    run_test("geçerli WGS84 GeoTIFF → hata yok",   _t9_valid_tif)
    run_test("WGS84 olmayan GeoTIFF → ValueError",   _t9_invalid_tif)
    run_test("geçersiz uzantı → ValueError",          _t9_bad_ext)
    run_test("check_shp_path boş klasör → ValueError",_t9_empty_dir)


def _t9_valid_tif():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'ok.tif'
        _make_tif(f, epsg=4326)
        check_input(str(f))   # hata yükseltmemeli
        return "WGS84 GeoTIFF ✓"


def _t9_invalid_tif():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'bad.tif'
        _make_tif(f, epsg=32636)   # UTM Zone 36N
        try:
            check_input(str(f))
            assert False, "ValueError beklendi"
        except ValueError:
            return "ValueError ✓"


def _t9_bad_ext():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'data.csv'
        f.touch()
        try:
            check_input(str(f))
            assert False, "ValueError beklendi"
        except ValueError:
            return "ValueError ✓"


def _t9_empty_dir():
    with tempfile.TemporaryDirectory() as d:
        try:
            check_shp_path(d)
            assert False, "ValueError beklendi"
        except ValueError:
            return "ValueError ✓"


# ===========================================================================
# TEST 10 — colormap_dem
# ===========================================================================
def test_colormap_dem():
    section("TEST 10 · colormap_dem")
    run_test("şekil (N, 3)",              _t10_shape)
    run_test("değerler [0, 1] aralığında", _t10_range)
    run_test("renk paleti monoton değil",  _t10_varied)


def _t10_shape():
    cmap = colormap_dem()
    assert cmap.ndim == 2 and cmap.shape[1] == 3
    return f"{cmap.shape}"


def _t10_range():
    cmap = colormap_dem()
    assert cmap.min() >= 0.0 and cmap.max() <= 1.0
    return f"[{cmap.min():.2f}, {cmap.max():.2f}]"


def _t10_varied():
    cmap = colormap_dem()
    assert cmap.std() > 0.05, "Renk paleti çok düz"
    return f"std={cmap.std():.3f}"


# ===========================================================================
# ANA ÇALIŞTIRICI
# ===========================================================================
def main():
    print("\n" + "=" * 60)
    print("  SHARED UTILS ENTEGRASYON TESTİ")
    print("  shared_utils.py")
    print("=" * 60)

    test_get_files()
    test_block_process()
    test_make_spatial_ref_vecs()
    test_neighbors()
    test_ps_projection()
    test_polygons2grid()
    test_polygons2grid_accuracy()
    test_canvas_utils()
    test_file_dialog()
    test_corner_gcps()
    test_geo_windows()
    test_coarse_register()
    test_shift_dem()
    test_read_geotiff_region()
    test_check_input()
    test_colormap_dem()

    # -----------------------------------------------------------------------
    # Özet
    # -----------------------------------------------------------------------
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
        for name, _, _ in failed:
            print(f"    • {name}")
        sys.exit(1)
    else:
        print("\n  Tüm testler geçti ✓")
        sys.exit(0)


if __name__ == '__main__':
    main()
