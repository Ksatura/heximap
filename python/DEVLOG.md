# DEVLOG — Heximap Python Port

> **Repo:** https://github.com/Ksatura/heximap/tree/master/python  
> **Son güncelleme:** 2026-12-28 (`e7de407` üzerine: kaba pencere hizalama, rektifikasyon hata kontrolü)

---

## 1. Proje Genel Bakış

**HEXIMAP** (HEXagon IMagery Automated Pipeline), ABD istihbarat uydusu KH-9 Hexagon'dan
elde edilen gizliliği kaldırılmış stereo görüntülerden otomatik DEM (Sayısal Yükseklik
Modeli) ve ortofoto üretmeye yarayan bir fotogrametri sistemidir.

- **Orijinal:** MATLAB (Maurer & Rupper 2015; Maurer et al. 2019)
- **Bu repo:** MATLAB kodunun Python 3 portu (Streamlit arayüzü dahil)
- **Görüntü kaynağı:** USGS EarthExplorer → Declassified Data → Declass 2
- **Desteklenen tarama:** KH-9 "Lower Resolution Mapping Camera", 7 µm tarama
- **Koordinat sistemi:** Tüm harici girdi WGS84, yükseklik metre cinsinden

### Kısıtlar (orijinal MATLAB'dan miras)
- Düz arazi (degenerate fundamental matrix) başarısız olabilir
- Kar, gölge, su üzerinde stereo eşleştirme boşluk bırakır
- Otomatik jeoreferanslama bazı durumlarda manuel kontrol gerektirir

---

## 2. Repo Yapısı

```
python/                           # AKTİF Python portu (CI bunu test eder: python/**)
├── app.py                        # Streamlit arayüzü (v6)
├── pipeline_runner.py            # Adımlar arası köprü katmanı
├── requirements.txt
├── logo/logo.png                 # Opsiyonel
│
├── shared/
│   ├── utils.py                  # make_rot_mat, rotro2eu, triangulate, absor, estimate_transform_ransac, get_files
│   ├── estimate_transform_ransac.py  # ayrı modül (main/shared ile aynı)
│   ├── grid2grid.py
│   └── geo_optimize.py           # Georef: ll2utm, points2grid, normals, align_dem (ICP), optimize_dem, geo_opti_trans, geo_init_trans
│
├── 1_stitch/sti_stitch.py        # Görüntü yarılarını birleştirme (RANSAC)
├── 2_extract/
│   ├── ext_read_sort.py          # Okuma + stereo çift sıralama
│   ├── ext_windows.py            # Pencere seçimi
│   ├── ext_filter_images.py      # Histogram eşitleme, Wiener
│   ├── ext_init_bundle.py        # Kamera kalibrasyonu, başlangıç bundle
│   ├── ext_stereo_rect.py        # ORB + epipolar rektifikasyon
│   └── ext_disparity.py          # Çok ölçekli SGBM
├── 3_georef/                     # BOŞ (__init__.py) — georef kodu shared/geo_optimize.py içinde
├── 4_rasterize/ras_export.py     # ras_dem, ras_ortho, ras_clean, ras_smooth, mesh_denoise
└── tests/integration_test_stitch.py
```

> ⚠ **Çift kopya sorunu:** `main/` (orijinal MATLAB ağacı) altında da `.py` dosyaları duruyor
> (`main/1_stitch/sti_stitch.py`, `main/2_extract/ext_*.py`, `main/4_rasterize/ras_export.py`,
> `main/shared/{utils,grid2grid,estimate_transform_ransac,shared_utils}.py`,
> `main/3_georef/geo_optimize.py`). Bunlar `python/` ile birebir aynı değil
> (2026-12-25 diff: `utils.py` 248, `geo_optimize.py` 127, `ext_init_bundle.py` 41 satır fark;
> `grid2grid.py` ve `estimate_transform_ransac.py` aynı). Düzeltmeler yalnızca `python/` tarafına
> yapılıyor — `main/` kopyaları eskidir, **ama kökteki `integration_test_*.py` dosyaları (CI) hâlâ `main/` kopyalarını
> import ediyor** (§6-6); bu yüzden `main/` kopyaları şimdilik silinmemeli.

---

## 3. Pipeline Akışı

```
[Kullanıcı]
    │
    ▼
app.py (Streamlit)
    │   stitch_pairs, extract_params, georef_params, rasterize_params
    ▼
pipeline_runner.py
    ├─► run_stitch()      → .npz (Image + Transform + SpatialTrans)
    ├─► run_extract()     → win_obj (TriangulatedPoints + GeorefInfo)
    ├─► run_georef()      → win_obj (Triangulated2WorldTransform eklendi)
    └─► run_rasterize()   → DEM GeoTIFF + ortofoto GeoTIFF
```

### Adım arayüzleri (pipeline_runner.py)

#### run_stitch(params)
| Parametre | Tip | Açıklama |
|---|---|---|
| `file_l`, `file_r` | str/Path | Sol ve sağ GeoTIFF yolları |
| `corners_l`, `corners_r` | `[[x,y],[x,y]]` | Orijinal piksel uzayında köşe çiftleri |

Çıktı output dict: `npz_files` (üretilen .npz yolları listesi)

#### run_extract(params)
| Parametre | Tip | Açıklama |
|---|---|---|
| `hex_files` | list[Path] | Stitch .npz çıktıları |
| `resolution` | str | `'1/2'` \| `'1/4'` \| `'Full'` \| `'1/8'` |
| `block_size` | int | SGBM blok boyutu (3–15, tek) |
| `gcp_triangulated` | ndarray (3,K) | Yerel stereo koordinatlar — GCP |
| `gcp_world` | ndarray (3,K) | WGS84 [lon,lat,alt] — GCP |

Çıktı output dict: `rect_l`, `rect_r`, `disp_l`, `disp_r`, **`win_obj`**

`win_obj` yapısı (geo_init_trans'ın beklediği):
```python
{
  "TriangulatedPoints": ndarray,   # (3 veya 4, N)
  "GeorefInfo": {
    "Initial": {
      "GroundControlPoints": {
        "Triangulated": ndarray,   # (3, K) — yerel
        "World":        ndarray,   # (3, K) — WGS84
      }
    }
  },
  # + disp_l'nin tüm key'leri: RectImage, Window, Disparity, ...
}
```

#### run_georef(params)
| Parametre | Tip | Açıklama |
|---|---|---|
| `win_obj` | dict | run_extract çıktısı |
| `ref_path` | str/Path | Referans DEM (GeoTIFF, WGS84) |
| `shp_path` | str/Path\|None | Maske shapefile (opsiyonel) |
| `get_ref_dem_fn` | callable | `(mBnd, ref_path) → (dem, vLon, vLat)` |
| `absor_fn` | callable | Varsayılan: `estimate_transform_ransac` |

Çıktı output dict: `init_result` (win_obj + dönüşüm eklendi), `opti_result`

`opti_result` yapısı:
```python
{
  "win_obj": ...,
  "zone": "36", "hemi": "N",
  "trans": ndarray (4,4),
  "AlignmentOutput": ..., "OptimizationOutput": ...,
  "verticalRMSE": float,
}
```

#### run_rasterize(params)
| Parametre | Tip | Açıklama |
|---|---|---|
| `win_obj` | dict | run_georef çıktısından alınan |
| `save_path` | str/Path | Çıktı klasörü |
| `do_clean` | bool | DEM temizleme |
| `do_median` | bool | Medyan filtresi |
| `do_denoise` | bool | Denoising |
| `export_ortho` | bool | Ortofoto dışa aktarma |

---

## 4. Dosya Durumları

| Dosya | Durum | Notlar |
|---|---|---|
| `app.py` | ✅ | v7: köşe seçimi, dosya/klasör seçici, kenar çubuğu logosu düzeltildi (#25–28) |
| `shared/canvas_utils.py` | ✅ | canvas nesnelerini piksele çevirir (Fabric 6 `Circle`) |
| `shared/file_dialog.py` | ✅ | zenity → tkinter dosya/klasör seçici, hatalar görünür |
| `pipeline_runner.py` | ✅ (tek pencere) | `run_georef` artık `geo_apply_trans` çağırıyor → `TriangulatedPointsGeoref` üretiliyor |
| `shared/utils.py` | ✅ | absor + RANSAC |
| `shared/shared_utils.py` | ✅ | `polygons2grid` shapely'siz yol (Polygon/MultiPolygon/delik) + pyshp/fiona okuyucu |
| `shared/geo_optimize.py` | ✅ (ICP gerçek open3d ile test edilmedi) | + `geo_apply_trans`, `geo_get_ref_dem`, `curvature_correction` (ras_export'tan taşındı), `geo_init_trans` ölçekli GCP fit |
| `2_extract/ext_disparity.py` | ✅ | değiştirilmedi |
| `2_extract/ext_init_bundle.py` | ✅ | değiştirilmedi |
| `1_stitch/sti_stitch.py` | ⬜ | incelenmedi; inlier oranı yalnızca `print` ediliyor (satır ~297) |
| `4_rasterize/ras_export.py` | ⚠ | `ras_dem` sentetik zincirde çalıştı; `ras_ortho` hâlâ eksik girdi bekliyor (§6-1) |

---|---|---|---|
| `app.py` | v6 | ✅ | GCP paneli eklendi |
| `pipeline_runner.py` | — | ✅ | win_obj inşası, disp unpack, absor_fn |
| `shared/utils.py` | — | ✅ | absor + RANSAC eklendi |
| `shared/geo_optimize.py` | — | ✅ | indeksleme + boyut hataları düzeltildi |
| `2_extract/ext_disparity.py` | — | ✅ | değiştirilmedi (okundu) |
| `2_extract/ext_init_bundle.py` | — | ✅ | değiştirilmedi (okundu) |
| `1_stitch/stitch.py` | — | ⬜ | henüz incelenmedi |
| `4_rasterize/rasterize.py` | — | ⬜ | henüz incelenmedi |

---

## 5. Çözülen Hatalar (Kronolojik)

### Oturum 1 — utils.py + geo_optimize.py

| # | Hata | Kök Neden | Düzeltme |
|---|---|---|---|
| 1 | `absor_fn` eksik | `utils.py`'de `absor` fonksiyonu yoktu | Horn 1987 kuaterniyon + RANSAC sarmalayıcı eklendi |
| 2 | `pts_w.T[2:3]` yanlış shape | `(3,K).T[2:3]` → `(1,3)` döner, `(1,K)` bekleniyor | `pts_w[2:3, :]` olarak düzeltildi |
| 3 | `(4,4) @ (3,N)` boyut hatası | `tri_pts` homojen satır eksikti | `tri_pts (3,N)` ise `np.vstack([tri_pts, ones])` |

### Oturum 1 — pipeline_runner.py (iterasyon 1)

| # | Log Hatası | Kök Neden | Düzeltme |
|---|---|---|---|
| 4 | `geo_init_trans() missing argument 'absor_fn'` | Çağrıda `absor_fn` geçirilmiyordu | `from shared.utils import absor, estimate_transform_ransac`; varsayılan `estimate_transform_ransac` |
| 5 | `progress_cb` imza uyumsuzluğu | `lambda s, t, m:` vs `lambda msg:` | `lambda msg: _log(f"  {msg}")` |
| 6 | `geo_opti_trans` çift çağrı | `geo_init_trans` zaten içinde çağırıyor | Dış çağrı kaldırıldı; `sGeo` üzerinden extract |

### Oturum 1 — pipeline_runner.py (iterasyon 2)

| # | Log Hatası | Kök Neden | Düzeltme |
|---|---|---|---|
| 7 | `'NoneType' is not subscriptable` | `win_obj` her zaman `None` geliyordu | `bundle_result` eski key; `output["win_obj"]` doğrudan |
| 8 | Traceback gizleniyordu | `except` bloğunda sadece `str(exc)` | `traceback.format_exc()` log'a eklendi |

### Oturum 1 — pipeline_runner.py + app.py (iterasyon 3)

| # | Sorun | Kök Neden | Düzeltme |
|---|---|---|---|
| 9 | `win_obj` hala `None` | `ext_disparity` `(obj_l, obj_r)` **tuple** döndürüyor, dict değil | `disp_l, disp_r = ext_disparity(...)` unpack |
| 10 | `GeorefInfo` / `TriangulatedPoints` yok | Hiçbir extract modülü bunları üretmiyor | `pipeline_runner.run_extract` içinde `win_obj` inşa edildi |
| 11 | GCP verisi arayüzde yok | `georef_params`'ta alan tanımlı değildi | `app.py`'ye GCP textarea paneli + `_parse_gcp_json()` eklendi |
| 12 | `app.py` `bundle_result` eski key | `georef_params` ve `rasterize_params` aktarım zincirleri eskiydi | Tüm aktarımlar güncellendi |

---

### Oturum 2 — GCP eşleştirme + align_dem (2026-12-23 / 24)

| # | Sorun | Kök Neden | Düzeltme | Commit |
|---|---|---|---|---|
| 13 | GCP eşleştirme yanlış piksele bakıyordu | `ImagePoints` orijinal uzayda, Disparity ise geçerli-piksel indeksiyle okunuyordu | Eşleştirme Disparity geçerli-piksel indeksi üzerinden | `b01028f` |
| 14 | `align_dem`: `n_moving[valid]` boyut uyumsuzluğu | `valid` değişkeni `n_ref` için yeniden atanıp moving normallerini indekslemek için de kullanılıyordu | `valid_ref` ayrıldı, `n_moving` doğrudan kullanılıyor | `dc65767` |
| 15 | `align_dem`: PointToPlane ICP çalışmazdı | `pcd_ref.normals` hiç atanmıyordu | `pcd_ref.normals = n_ref` (filtrelenmiş) | `dc65767` |
| 16 | Düzeltme yanlış dosyaya hedeflenmişti | `fix_align_dem.py` `main/3_georef/geo_optimize.py` (eski kopya) üzerinde çalışıyordu; ayrıca "n_moving[idx]" hatası zaten yoktu | Script ve `.bak` silindi; düzeltme `python/shared/geo_optimize.py`'ye yapıldı | `dc65767` |
| — | README + requirements (pandas, open3d notu) | — | — | `edbdd5f` |

> Ders: düzeltme script'i yazmak yerine doğrudan `python/` altındaki dosyaya patch uygula;
> `main/` kopyalarına dokunma.

### Oturum 3 — geoApplyTrans portu (2026-12-26)

| # | Sorun | Kök Neden | Düzeltme |
|---|---|---|---|
| 17 | `run_rasterize` `KeyError` verirdi | `TriangulatedPointsGeoref` hiçbir adımda üretilmiyordu | `geo_optimize.geo_apply_trans` (MATLAB `geoApplyTrans.m`) portlandı, `run_georef`'e bağlandı |
| 18 | GCP dönüşümü ölçeksizdi, sonuç **sessizce** yanlıştı | `geo_init_trans` `absor_fn(a, b)` çağırıyordu; MATLAB `absor(...,'doScale',1)` | `do_scale=True`. Sentetik sahnede ölçeksiz: median 1,2 km yatay sapma, dikey RMSE 4,4 m (<50 eşiği, hata verilmedi); ölçekli: ~0,1 m |
| 19 | `curvature_correction` ölçeksiz varsayılanla çalışıyordu, NaN'larda bozuluyordu | `ras_export.py` içindeki sürüm absor_fn zorunlu tutuyordu; pyproj NaN→inf | `geo_optimize.py`'ye taşındı; varsayılan ölçekli absor, sonlu olmayan noktalar NaN kalır, alt küme sabit tohumla seçilir (önce çalıştırmalar arası ~0,7 m oynuyordu) |
| 21 | `get_ref_dem_fn` hiçbir yerde bağlı değildi (`None` geçiliyordu) | Python'da `geoGetRefDem.m` karşılığı yoktu | `geo_optimize.geo_get_ref_dem` (WGS84 CRS kontrolü, `>9000`/`<-500` → NaN, %10 tampon, kapsama kontrolü); `run_georef` varsayılanı |
| 22 | UI'daki `shp_path` (maske) sessizce yok sayılıyordu | `geo_opti_trans` maskeyi her zaman sıfır yapıyordu | `prepare_unstable_mask` (MATLAB `prepareRefDem.m` lM kısmı) bağlandı; DEM'in %17'si bozukken RMSE 94,0 m → 1,06 m |
| 23 | Shapefile okuyucu sessizce boş maske döndürüyordu | `_load_shapefile` `fiona` yoksa uyarı + `[]` döndürüyordu; `fiona` requirements'ta da yoktu | pyshp (saf Python) → fiona; ikisi de yoksa `ImportError`; poligon olmayan shapefile `ValueError` |
| 24 | shapely'siz yol yalnızca ilk halkayı kullanıyordu | MultiPolygon'da `coordinates[0]` bir halka değil poligon; delikler yok sayılıyordu | even-odd ile tüm halkalar, MultiPolygon/GeometryCollection; shapely artık yalnızca hızlandırıcı. `shapely.vectorized` (2.1+ kaldırılıyor) yerine `shapely.contains_xy` |
| 25 | **Köşe seçimi hep `0/2`** | `streamlit-drawable-canvas 0.13.0` (Fabric.js 6) nokta nesnesinin `type` değeri `"Circle"` (büyük harf); ayrıştırıcı yalnızca küçük harfli `circle/point/path` tanıyordu → hiç nokta bulamıyordu. Küçük harfli tipte bile merkezi `(left+r, top+r)` hesaplıyordu (gerçek: tıklama 300,200 → tahmin 299,208) | `shared/canvas_utils.py`: tip büyük/küçük harf duyarsız, merkez `left + (0.5−originX)·(2r+strokeWidth)·ölçek` (Fabric 6.9.1 ile doğrulandı). Eski ayrıştırıcı gerçek Fabric 6 çıktısında `[]` döndürüyor |
| 26 | Dosya seçici sonucu arayüze ulaşmıyordu | (a) `_ZENITY_RESULTS` modül düzeyinde `{}` idi; Streamlit her rerun'da betiği yeni isim alanında çalıştırdığı için thread eski sözlüğe yazıyordu; (b) Stitch `text_input(key=…, value=…)`: sonuç `pair[...]`'a yazılıyor, widget eski değeriyle geri yazıyordu | (a) kalıcı `@st.cache_resource` deposu; (b) sonuç `session_state[widget_anahtarı]`'na widget oluşmadan önce yazılıyor. AppTest ile yeniden üretildi (eski: alan boş `''`) |
| 27 | Seçici hataları sessizce yutuluyordu; Windows/macOS desteği yoktu | `except Exception: pass`; yalnızca `zenity` | `file_dialog.py`: zenity yoksa tkinter, ikisi de yoksa uyarı; iptal ≠ hata |
| 28 | Logo ana başlıktaydı, 1,4 MB PNG her rerun'da gömülüyordu; çalışma klasörü için seçici yoktu | — | Logo kenar çubuğunun en üstünde (≤150 px, duyarlı, 300 px'e küçültülüp önbelleklenir: ~100 KB); “📂 Klasör Seç” butonu; başlık bandında metin başlık |
| 29 | Stitch'i tek başına çalıştıracak düğme yoktu; tek "Pipeline'ı Çalıştır" düğmesi sayfanın en altındaydı ve doğrulama hataları da orada çıkıyordu | tek düğme + yan çubuk onay kutuları | ADIM 1 kutusunda **▶ Sadece Stitch'i Çalıştır** (hazır değilse devre dışı, nedeni yanında); yalnızca stitch adımını açar |
| 30 | Pipeline sonuçları (başarı mesajı, DEM önizleme) çizildikten hemen sonra siliniyordu | sonuç bloğu `st.rerun()` ile bitiyordu; yeni çalıştırma sonuç alanını boşaltıyordu | `session_state["run_summary"]`; `_render_run_summary()` her çalıştırmada çizer (test: sonuç sonraki rerun'da da görünür) |
| 31 | Yalnızca Stitch (veya Stitch+Extract) başarılı olsa bile "❌ Pipeline hata ile sonuçlandı" gösteriliyordu | başarı yalnızca Rasterize sonucuna bakıyordu | başarı = çalışan tüm adımların `done` olması; `.npz` yolları sonuçta listeleniyor |
| 32 | **Extract yanlış `SpatialTrans` kullanıyordu** | `run_extract` stitch'in `Transform`'unu (yarılar arası birleştirme dönüşümü, coğrafi DEĞİL) `SpatialTrans` diye `ext_sort_images` ve `_find_overlap`'e veriyordu. MATLAB'da `SpatialTrans` köşe koordinatlarından (extControlPoints.m) hesaplanan görüntü→enlem/boylam dönüşümüdür; sol/sağ sırasını ve iki karenin örtüşmesini belirler | Köşe koordinatları Stitch'te girilir, `.npz`'ye `CornerGCPs` + coğrafi `SpatialTrans` yazılır (`shared/corner_gcps.py`); Extract bunlar yoksa açık hatayla durur (eski sessiz davranış kaldırıldı) |
| 33 | Köşe koordinatları arayüzde yoktu | MATLAB bunları iletişim kutusuyla soruyordu; Python portunda `compute_spatial_transform` yazılmış ama bağlanmamıştı | ADIM 1'de kare başına NW/NE/SE/SW enlem-boylam alanları (virgül kabul, aralık ve dörtgen denetimi); geçerli değilse Stitch düğmeleri devre dışı |
| 34 | Extract'ı tek başına çalıştıran düğme yoktu | — | **▶ Sadece Extract'ı Çalıştır** + “📥 Son Stitch çıktılarını kullan” kısayolu |
| 35 | **Extract pencereleri yerde örtüşmüyordu** → rektifikasyon bozuk (`[38302 8657]` uyarısı, ekranda aşırı döndürülmüş görüntü) | Pencere, Stitch'te yarıları kesmek için tıklanan köşelerin merkezinden alınıyordu: her iki karede AYNI PİKSEL bölgesi. Ardışık kareler yerde onbinlerce piksel kayıktır; ORB eşleşmeleri anlamsız, `ext_stereo_rect` çıktı kutusu 1,5×'ı aşınca sessizce kesiyordu | `shared/geo_windows.py`: iki karenin coğrafi ayak izlerinin (dışbükey) kesişimi → merkezin iki görüntüdeki piksel karşılığı etrafında pencere; isteğe bağlı kullanıcı merkezi (enlem, boylam); log'da örtüşme yüzdesi |
| 36 | Rektifikasyon uyarıları yalnızca terminaldeydi | `warnings.warn` | `run_extract` UserWarning'leri Log'a `UYARI (rektifikasyon)` olarak taşır |
| 37 | Triangülasyon sessizce atlanıyor, `TriangulatedPoints = ImagePoints` (piksel!) oluyordu; "Georef için yeterli" yorumu yanlış | K/P matrisleri hiç üretilmiyor (aşağıda #22); ayrıca `a or b` numpy dizisinde `ValueError` verirdi | açık `TriangulationOK` bayrağı, log'da ⚠ uyarısı, sonuç alanında `st.warning`, `run_georef` bu çıktıyı reddeder; `or` → açık None kontrolü |
| 38 | Rektifikasyon hâlâ bozuktu (`[39919 20818]`, aşırı dönük görüntü) — pencereler coğrafi olarak doğru ama yeterince hizalı değildi | `ext_stereo_rect._block_match` her sol bloğu sağda AYNI konumda ±200 px tamponla arar. Köşe koordinatları km hatalıdır (≫200 px). Gerçekçi pinhole sentetik çiftte (iki kamera, taban B/H=0,4, hafif tutum farkı, engebe): 0 px hizasızlıkta inlier %95, dönüklük ≈0°, çıktı 1,08×1,02; 400 px'te inlier %4, dönüklük −59…−133°, çıktı ≈2× | `shared/coarse_register.py` (MATLAB `extInitTrans` karşılığı): sol pencere merkezi, sağ görüntüde ±2500 px'lik arama bölgesinde 1/8 çözünürlükte SIFT+RANSAC (benzerlik) ile bulunur, sağ pencere yeniden ortalanır. Sentetikte 0–600 px hizasızlığın hepsinde ~3–6 px hata, 540+ inlier |
| 39 | Aşırı büyük rektifikasyon uyarılıp çıktı girdi boyutuna kırpılıyordu (siyah kama + bozuk disparity) | `_transform_images`; kırpma olmasaydı 39919×20818'lik ızgara onlarca GB tutardı. MATLAB `extStereoRect.m`: `error('Rectified image is too large ... poor stereo rectification results')` | `RuntimeError` + yönlendirici mesaj; Log'a eşleşme sayısı ve dikey hata (medyan/%95) yazılır |
| 20 | CI testleri hiç başarısız olmuyordu | `run_test()` istisnaları yakalayıp `results`'a yazıyor, `test_*` sarmalayıcıları pytest'e yansıtmıyordu (kasıtlı kırılan testte bile `8 passed`) | `conftest.py`'ye otomatik fixture: kaydedilen başarısızlıklar pytest'i başarısız eder (sabotajla doğrulandı) |

## 6. Açık Sorunlar / Sonraki Adımlar

1. - [~] **Georef → Rasterize köprüsü: DEM yolu tamam, ortofoto yolu eksik.**
   `geo_apply_trans` `TriangulatedPointsGeoref`, `RegionID`, `WindowID` üretiyor; sentetik zincir
   (GCP → `run_georef` → `ras_dem`) çalıştı. `ras_ortho` hâlâ çalışmaz:
   (a) `sGeo['Final']` (`OptimizationOutput`/`AlignmentOutput` listeleri) bekliyor — MATLAB `geoOptimize.m`
   henüz portlanmadı; (b) `Initial['AlignmentOutput']`'ı 3x4 varsayıyor (`T_align[:3,:4] = ...`), Python `align_dem`
   4x4 döndürüyor → atama hatası; (c) `ReferenceLon/Lat/Dem` ve `Image`/`Window` anahtarlarını pipeline üretmiyor.
   **Çoklu pencere** (`c_r`, `ImagePoints`, `PoseMatrix`, `IntrinsicMatrix`) kodu yazıldı ve sentetik testli,
   ama `run_georef` tek pencereyle çağırıyor ve gerçek veride denenmedi.
2. - [x] **`get_ref_dem_fn`:** `geo_get_ref_dem` yazıldı ve `run_georef` varsayılanı yapıldı (sentetik GeoTIFF'lerle
   test edildi; gerçek DEM ile denenmedi). Bilinen kısıtlar: yalnızca kuzey-yukarı, coğrafi (lon/lat) raster;
   UTM DEM'ler hata verir (önce `gdalwarp -t_srs EPSG:4326`). Pencerenin <%50'si kapsanıyorsa hata, <%100 ise
   uyarı (eşik `min_coverage`, tasarım kararı — MATLAB'da yok). **Kararsız arazi maskesi (`shp_path`)
   artık çalışıyor** (#22–24); gerçek bir buzul/heyelan poligonu shapefile'ıyla denenmedi.
3. - [ ] **GCP akışı gerçek veriyle uçtan uca test edilmedi** (`gcp_triangulated` / `gcp_world`).
4. - [ ] **ICP gerçek `open3d` ile çalıştırılmadı:** `dc65767` yalnızca sözdizimi + uygulanabilirlik olarak
   doğrulandı. `python python/shared/geo_optimize.py` TEST 5 + gerçek veri ile denenmeli.
5. - [ ] **Pose matrisleri:** `ext_init_bundle` `IntrinsicMatrix` / `LeftPoseMatrix` / `RightPoseMatrix`
   değerlerini pencere dict'ine yazıyor (satır ~127-129). `pipeline_runner` bunları `rect_l/rect_r`'den
   `get` ile okuyor (satır ~469-472, fallback: `ImagePoints`); rect çıktısına taşındığı doğrulanmadı.
6. - [ ] **[ÖNEMLİ] CI yanlış ağacı test ediyor.** Kökteki `integration_test_{shared,georef,rasterize}.py`
   `main/3_georef` ve `main/shared` altındaki **eski** kopyaları import ediyor (`GEOREF_DIR = REPO_ROOT/"main"/"3_georef"`);
   `ci.yml` bu kök testleri çalıştırıyor ama yalnızca `python/**` değişince tetikleniyor. Sonuç: `python/shared/geo_optimize.py`
   ve düzeltmeleri (`dc65767` dahil) CI'da hiç test edilmiyor. `main/3_georef/geo_optimize.py` bu yüzden **silinemez**:
   silinirse üç test dosyası `geo_optimize` import hatası verir. Plan: testleri `python/` ağacına yönlendir →
   CI yeşil mi kontrol et → ancak sonra `main/**/*.py` kopyalarını kaldır.
7. - [ ] **`sti_stitch.py` incelenmedi:** RANSAC inlier oranı `print` ediliyor, çıktıya yazıldığı doğrulanmadı.
8. - [ ] **Test kapsamı:** `python/tests/` yalnızca stitch içeriyor; extract/georef/rasterize için test yok.
9. - [ ] **Bilinen kısıtlar (README ile aynı):** GCP sütun sırası varsayımı, düz arazi/kar/gölge, `open3d` opsiyonel
   (yoksa ICP birim matrisle atlanıyor, uyarı verir).
10. - [ ] **`ras_dem` çözünürlük kestirimi sıra varsayıyor:** ardışık noktaların farkına bakıyor (MATLAB gibi);
    `TriangulatedPoints` raster sırasında değilse DEM 2x2 boş çıkar (sentetik rastgele sıralı girdide yaşandı).
    MATLAB'daki "en sık ilk 3 fark" yöntemi yerine `median` kullanıyor — gerçek veride doğrulanmalı.
11. - [ ] **`geo_init_trans` doğrulaması yalnızca dikey RMSE'ye bakıyor** (eşik 50 m). Yatay hatalar bunu
    geçebiliyor (bkz. #18). Yatay kontrol (örn. GCP artıkları) eklenmeli.
12. - [ ] **`absor_fn` sözleşmesi:** `geo_init_trans` artık `absor_fn(src, dst, do_scale=True)` çağırıyor;
    özel `absor_fn`'ler `do_scale` kabul etmeli (`absor` ve `estimate_transform_ransac` ediyor).
13. - [ ] **Tam metreye yuvarlanmış (int16) referans DEM yatay hizalamayı bozabilir.** Sentetik pürüzsüz arazide
    aynı sahne float32 DEM ile 0,0 m, int16 DEM ile 14–20 m (max ~55 m) yatay sapma verdi; çözünürlüğü
    0,001°→0,0003° artırmak düzeltmedi, dikey RMSE ise daha da düştü (0,97→0,37 m). Yani dikey RMSE yatay
    doğruluğu garanti etmiyor (#11). Gerçek, engebeli arazide etkisi daha az olabilir — gerçek veride ölç.
14. - [ ] **`shared_utils.check_input` yalnızca `.tif` uzantısını kontrol ediyor** (`.tiff`, `.TIF` değil —
    `.lower()` var ama `.tiff` atlanıyor); UI `.tiff` dosyalarına izin veriyor. `geo_get_ref_dem` kendi CRS
    kontrolünü yapıyor, bu hata onu etkilemiyor.
15. - [x] **`shapely`/`pyshp`:** `requirements.txt`'e eklendi (ikisi de hafif, GDAL getirmiyor). shapely yoksa
    `polygons2grid` numpy yoluna döner; pyshp (veya fiona) yoksa shapefile okunamaz ve `ImportError` verilir.
    Not: `fiona` bilerek seçilmedi — rasterio ile iki ayrı GDAL kopyası yüklemek sorun çıkarabiliyor.
16. - [ ] **Köşe seçimi gerçek tarayıcıda elle denenmedi.** Ayrıştırıcı gerçek Fabric.js 6.9.1 çıktısıyla, arayüz
    Streamlit `AppTest` ile (sahte dosya seçici) doğrulandı; canvas'ın tarayıcıdaki `background_image_fit`
    ("contain") ölçek/ofseti (`result.background_fit`) kullanılmıyor. Canvas boyutu görüntüyle aynı orantıda
    üretildiği için fark ≤1 px beklenir — gerçek bir KH-9 önizlemesinde köşe koordinatlarını bir kez kontrol edin.
17. - [ ] **Dosya seçici yalnızca sunucu kullanıcının makinesindeyse anlamlı** (yerel pencere açar); uzak/Docker
    çalıştırmada yol elle yazılmalı. `_dialog_store` süreç genelinde paylaşılır (tek kullanıcılı yerel kullanım varsayımı).
23. - [ ] **Sentetik testin sınırı (dürüst not):** İlk denemem saf yatay kaymalı (epipol sonsuzda) *dejenere* bir çift kullandı;
    orada `stereoRectifyUncalibrated` keyfi 117°–163° döndürdü. Bu gerçekçi değildi ve geri alındı; gerçekçi pinhole çiftte
    algoritma hizalı pencerede düzgün çalışıyor. Ancak epipol sonsuza yakınken ortak dönüklük kötü şartlıdır (100 px
    hizasızlıkta bile −25° görüldü); MATLAB da aynı OpenCV çağrısını kullanır. Gerçek KH-9 çiftiyle doğrulanmadı.
24. - [ ] **Köşe koordinatı → piksel eşlemesi tüm dikilmiş görüntü boyutunu kullanır** (MATLAB ile aynı), veri alanının
    (film kenarları, veri şeridi: “Veri satırı aralığı 39-32926”) dışındaki kenar boşluklarını hesaba katmaz; bu, köşe
    hatasına eklenir. ML ile köşe tespiti gerekmez; klasik kenar/eşik analiziyle veri alanı bulunabilir. Stitch'in kendisi
    sağlıklı görünüyor (RANSAC inlier %81/%67, dönüklük 0,24°/0,04°).
22. - [ ] **[KRİTİK, SIRADAKİ İŞ] Extract'ta 3B yok.** MATLAB `mainExtract.m` sırası: köşe koordinatları → `extSortImages` →
    **`extInitTrans`** (tam görüntülerle F matrisi, K, göreli poz P1/P2, kaba homografi H) → pencere seçimi →
    `extDisparityLoop` (H ile rektifikasyon + disparity) → **`extBundleAdjustLoop`** → **`extTriangulateLoop`**.
    Python `run_extract` `ext_init_trans`/`ext_bundle_adjust`'ı yükleyip HİÇ çağırmıyor; `ext_stereo_rect` homografileri
    pencere kırpıntılarından kendi başına kestiriyor; `extTriangulate` portu yok (yalnızca `shared.utils.triangulate`).
    Sonuç: DEM üretilemez. Önce bu üç halka bağlanmalı (Georef/otomatik GCP bunun üzerine kurulur).
18. - [ ] **Otomatik GCP (MATLAB `geoControlPoints.m` automatic) — #22'ye bağlı:** MATLAB, GCP'leri elle girmeden üretir:
    (1) örnek görüntü noktalarını `SpatialTrans` ile enlem/boylama çevirip `absor(...,'doScale')` ile kaba dönüşüm,
    (2) triangüle DEM'i referans DEM ile anahtar nokta/tanımlayıcı (6 ölçek) + RANSAC ile eşleştirip GCP'leri iyileştirir;
    sonra `geoOptiTrans` (ICP + downhill simplex, referans DEM'e karşı enlem/boylam/Z düzeltmesi — Python'da `geo_opti_trans`
    olarak VAR; ICP `open3d` ister). Aşama 1'den önce `ext_disparity._compute_image_points` çıktısının pencere-göreli mi
    mutlak mı olduğu doğrulanmalı (MATLAB `Window` ofseti ekler).
19. - [ ] **Köşe → dönüşüm varsayımları:** sol kenar = kuzey (MATLAB ile aynı); Python afin uyumu kullanır, MATLAB
    nonreflective similarity. USGS örnek değerlerinde (DZB1211-500032L005) köşe artığı 0,0065° (~700 m): metaverinin kendisi
    kusurlu, GCP olarak ±km doğruluk beklenmeli.
20. - [ ] **`_find_overlap` eksen-hizalı kutu kesişimi kullanıyor** (MATLAB `polybool` ile çokgen kesişimi). Döndürülmüş
    kareler için örtüşme biraz fazla tahmin edilebilir; `shapely` artık mevcut, çokgen kesişimine geçilebilir.
21. - [ ] **Eski `.npz` dosyaları** (köşe koordinatı olmadan üretilenler) Extract'ta reddedilir; Stitch'i koordinatlarla
    yeniden çalıştırın. Ayrıca `run_extract` K/P matrisleri yoksa `ImagePoints`'i 'triangüle' diye kullanıyor (log'da
    “Triangulasyon atlandı”) — Georef için anlamsız; bu satırı gördüğünüzde bildirin (#5).

---

## 7. MATLAB → Python Referans Tablosu

| Python dosyası | MATLAB karşılığı |
|---|---|
| `shared/utils.py::make_rot_mat` | `shared/makeRotMat.m` |
| `shared/utils.py::rotro2eu` | `shared/fileExchange/voicebox/rotro2eu.m` |
| `shared/utils.py::triangulate` | `shared/triangulate.m` |
| `shared/utils.py::get_files` | `shared/getFiles.m` |
| `shared/utils.py::absor` | `shared/absor.m` (Horn 1987) |
| `shared/utils.py::estimate_transform_ransac` | `shared/estimateTransformRansac.m` |
| `shared/grid2grid.py` | `shared/grid2grid.m` |
| `shared/geo_optimize.py::geo_init_trans` | `3_georef/geoInitTrans.m` |
| `shared/geo_optimize.py::geo_opti_trans` | `3_georef/geoOptiTrans.m` |
| `shared/geo_optimize.py::ll2utm` | `shared/ll2utm.m` |
| `2_extract/ext_disparity.py` | `2_extract/extDisparity.m` |
| `2_extract/ext_filter_images.py` | `2_extract/extFilterImages.m` |
| `2_extract/ext_read_sort.py` | `2_extract/extReadImage.m`, `extSortImages.m` |
| `2_extract/ext_windows.py` | `2_extract/extChooseWindows.m` |
| `1_stitch/sti_stitch.py` | `1_stitch/stiStitch.m` |
| `4_rasterize/ras_export.py` | `4_rasterize/rasDem.m`, `rasOrtho.m`, `rasClean.m`, `rasSmooth.m` |
| `shared/geo_optimize.py::geo_apply_trans` | `3_georef/geoApplyTrans.m` |
| `shared/geo_optimize.py::curvature_correction` | `shared/curvatureCorrection.m` |
| `shared/geo_optimize.py::geo_get_ref_dem` | `3_georef/geoGetRefDem.m` (+ `shared/readGeotiffRegion.m` → `shared_utils.read_geotiff_region`) |
| *(yok)* | `3_georef/geoOptimize.m`, `prepareRefDem.m` (maske) — **henüz portlanmadı** |
| `2_extract/ext_init_bundle.py` | `2_extract/extInitBundle.m` |
| `2_extract/ext_stereo_rect.py` | `2_extract/extStereoRect.m` |

---

## 8. Bağımlılıklar

Kaynak: `python/requirements.txt` (sürüm alt sınırlarıyla).

```
streamlit>=1.35.0
streamlit-drawable-canvas>=0.9.3
numpy>=1.26.0
Pillow>=10.0.0
opencv-python>=4.9.0
scipy>=1.12.0
scikit-image>=0.22.0
rasterio>=1.3.9
pyproj>=3.6.0
matplotlib>=3.8.0
pandas>=2.0.0
# open3d        # opsiyonel — ICP hizalama için
```

Sistem paketleri (pip ile kurulmaz): `zenity` (Linux/X11 dosya seçici), `libgl1` (OpenCV).
CI: Python 3.10 ve 3.11, `ruff check python/`.

---

## 9. Yeni Chat için Başlangıç Mesajı Şablonu

```
DEVLOG.md + [ilgili dosyalar] ekliyorum. 
Kaldığımız yerden devam edelim.
Açık sorun: [DEVLOG §6'dan ilgili madde]
```
