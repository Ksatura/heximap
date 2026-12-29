# HEXIMAP — Python Port

KH-9 Hexagon uydu görüntülerinden sayısal yükseklik modeli (DEM) üretimi için
Python pipeline'ı ve modern Streamlit arayüzü.

---

## Mimari

```
┌─────────────────────────────────────────┐
│           Arayüz Katmanı                │
│   app.py (Streamlit)  │  QGIS eklentisi │
└──────────────┬──────────────────────────┘
               │  yalnızca run_* çağırır
┌──────────────▼──────────────────────────┐
│         pipeline_runner.py              │
│   Köprü — core'a tek giriş noktası      │
└──┬───────┬───────┬────────┬─────────────┘
   │       │       │        │
 1_stitch 2_extract 3_georef 4_rasterize   shared/
```

`pipeline_runner.py` köprü katmanı, `importlib` ile rakamla başlayan
klasörlerden (`1_stitch/`, `2_extract/`, `3_georef/`, `4_rasterize/`)
modül yükler. Arayüz katmanları core koda hiç dokunmaz.

---

## Kurulum

```bash
git clone https://github.com/Ksatura/heximap.git
cd heximap/python

# Sanal ortam (önerilen) — repodan bağımsız, sabit bir konumda oluşturun
python3 -m venv ~/heximap-env
source ~/heximap-env/bin/activate      # Windows: %USERPROFILE%\heximap-env\Scripts\activate

pip install -r requirements.txt
```

> **`No such file or directory` hatası mı alıyorsunuz?** `source heximap-env/bin/activate`
> **göreli** bir yoldur; yalnızca ortamın bulunduğu klasörde çalışırken işe yarar.
> Ortamı yukarıdaki gibi ev dizininde oluşturduysanız her zaman tam yolu kullanın:
> `source ~/heximap-env/bin/activate`. Dosyanın var olduğunu `ls ~/heximap-env/bin/activate`
> ile doğrulayabilirsiniz; yoksa ortam başka bir yerdedir (`find ~ -name activate -path "*env*"`)
> veya yukarıdaki `python3 -m venv` komutuyla yeniden oluşturun.

### Sistem bağımlılıkları

```bash
# Ubuntu / Debian
sudo apt install zenity          # dosya seçici diyaloğu
sudo apt install libgl1          # OpenCV için

# macOS — zenity yerine tkinter ile değiştirilebilir
brew install zenity
```

---

## Çalıştırma

```bash
source ~/heximap-env/bin/activate
cd heximap/python
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır.

**Dosya / klasör seçici (📂):** Streamlit sunucusu kendi makinenizde çalışıyorsa yerel bir
pencere açılır. Linux'ta `zenity` (yoksa `python3-tk`), Windows/macOS'ta Python'un `tkinter`
modülü kullanılır; ikisi de yoksa arayüzde açık bir uyarı çıkar ve yolu elle yazabilirsiniz.
Uzak bir sunucuda çalışıyorsanız yolları elle girin.

---

## Pipeline Adımları

### Adım 1 — Stitch
KH-9 her kareyi iki yarı (a/b) olarak tarar. Bu adım:
- Sol ve sağ GeoTIFF yarılarını okur
- ORB özellik eşleştirmesi + RANSAC ile hizalama hesaplar
- Birleştirilmiş görüntüyü `.npz` olarak kaydeder

**Giriş:** İki GeoTIFF (`.tif`) + her biri için 2 köşe noktası  
**Çıkış:** Birleştirilmiş görüntü (`.npz`)

**Nasıl çalıştırılır:**
1. Kenar çubuğunda dosyaları seçin (📂), **🔍 Önizleme Yükle**'ye basın ve her görüntüde 2 köşeye tıklayın
   (1. tıklama üst-sol, 2. tıklama alt-sağ).
   Ardından **📍 Köşe koordinatları** kutusuna, görüntünün USGS EarthExplorer **Metadata** sayfasındaki
   NW/NE/SE/SW enlem-boylamlarını girin (MATLAB'daki iletişim kutusuyla aynı alanlar). Bunlar `.npz`'ye
   coğrafi `SpatialTrans` olarak yazılır; Extract'ın sol/sağ sırasını ve iki karenin örtüşmesini belirler.
   Kare için "✓ Kare 1 hazır" görünmelidir.
2. ADIM 1 kutusunun altındaki **▶ Sadece Stitch'i Çalıştır** düğmesine basın (kare hazır değilse devre dışıdır).
   Tüm pipeline için sayfanın en altındaki **▶ Pipeline'ı Çalıştır** düğmesini kullanın; hangi adımların
   çalışacağını kenar çubuğundaki onay kutuları belirler.
3. İlerleme sayfanın altındaki **📋 Log** bölümünde akar. Bitince `.npz` yolları Log'un altında listelenir.

> `.npz` dosyaları **çalışma klasörüne değil, sol GeoTIFF'in bulunduğu klasöre** yazılır.

### Adım 2 — Extract
Stereo görüntü çiftinden disparity haritası ve ham nokta bulutu üretir:
- Köşe koordinatlarından gelen coğrafi `SpatialTrans` ile sol/sağ sırasını ve iki karenin
  **yerdeki örtüşmesini** belirler; her iki karede de yerde AYNI noktaya ortalanmış pencere (varsayılan
  6000×6000 px) alır. Merkez, örtüşmenin ortasıdır; bulutlu/dokusuz ise "Pencere merkezi" alanına
  `enlem, boylam` girerek dokulu bir yer seçin.
- **Kaba hizalama:** köşe koordinatları km mertebesinde hatalı olabileceğinden, sol pencerenin merkezi sağ
  görüntüde geniş (±2500 px) bir bölgede düşük çözünürlükte (SIFT + RANSAC) aranır ve sağ pencere buna göre
  yeniden ortalanır. Bulunamazsa Log'da uyarı çıkar ve coğrafi pencereler kullanılır.
- `ext_filter_images`: histogram eşleştirme + CLAHE + Wiener filtresi
- `ext_stereo_rect`: ORB + epipolar rektifikasyon. Çıktı girdinin 1,5 katından büyük çıkarsa (MATLAB'daki gibi)
  **hata** verir; eskiden uyarıp çıktıyı sessizce kırpıyordu.
- `ext_disparity`: SGBM stereo eşleştirme

**Giriş:** İki `.npz` (köşe koordinatlı stitch çıktısı) — otomatik aktarılır  
**Çıkış:** Disparity haritası + rektifiye görüntü çifti

> ⚠ **Bilinen eksik:** kamera matrisleri (`ext_init_trans`, `ext_bundle_adjust`) ve 3B triangülasyon henüz
> Extract'a bağlı değil. Bu yüzden Extract çıktısı bir **DEM için yeterli değil**; Log'da
> "3B triangülasyon YAPILMADI" uyarısı görürsünüz ve Georef bu çıktıyı reddeder (bkz. `DEVLOG.md`).

### Adım 3 — Georef
Ham nokta bulutunu coğrafi koordinat sistemine dönüştürür:
- Yer kontrol noktaları (GCP) ile ilk dönüşüm tahmini (Horn 1987 + RANSAC)
- Referans DEM ile optimizasyon
- UTM projeksiyon

**Giriş:** Extract çıktısı + en az 3 GCP + referans DEM (`.tif`) + UTM dilimi  
**Çıkış:** Jeoreferanslanmış nokta bulutu

#### GCP (Yer Kontrol Noktaları) akışı
Georef, GCP olmadan anlamlı sonuç üretmez. Arayüzdeki **ADIM 2.5** paneli:

1. Önce yalnızca **Extract** adımını çalıştırın (Georef/Rasterize kapalı).
2. Panelde rektifiye sol görüntü üzerinde bir noktaya tıklayıp
   **GCP olarak ekle**'ye basın. Tıklanan piksel, disparite haritasındaki en
   yakın geçerli piksele eşlenir ve karşılık gelen yerel (triangulated) 3B
   koordinat otomatik alınır. Tablodaki **eşleşme (px)** sütunu bu eşleşmenin
   uzaklığıdır; büyükse (>5 px) o nokta güvenilmezdir.
3. Tabloya o noktanın WGS84 `lon / lat / alt` (m) değerlerini girin.
   En az 3 nokta gerekir; yoksa Georef başlatılmaz.
4. Extract'ı kapatıp Georef (+ Rasterize) ile devam edin. GCP'ler, Extract'ı
   yeniden çalıştırmadan önceki sonucun `win_obj`'ine eklenir.

> Not: Bu akış henüz gerçek KH-9 verisiyle uçtan uca test edilmemiştir.

### Adım 4 — Rasterize
Nokta bulutundan GeoTIFF DEM üretir:
- Opsiyonel: DEM temizleme, medyan filtresi, denoising
- Opsiyonel: ortofoto dışa aktarma

**Giriş:** Georef çıktısı + çıktı klasörü  
**Çıkış:** DEM GeoTIFF (`.tif`)

---

## Arayüz Özellikleri

- **Koyu tema** — IBM Plex Mono/Sans tipografi
- **Batch stitch** — dinamik kare çifti listesi, her çift bağımsız
- **Canvas köşe seçimi** — `streamlit-drawable-canvas` ile görüntü
  üzerinde 2 tıklama ile köşe koordinatı seçimi
- **GCP paneli** — rektifiye görüntüden nokta seçimi, WGS84 tablosu
  (`st.data_editor`), JSON ile içe/dışa aktarma
- **Dosya seçici** — Zenity GUI diyaloğu, thread-safe (UI donmaz)
- **Pipeline thread** — Queue tabanlı log/progress aktarımı
- **GeoTIFF önizleme** — `rasterio out_shape` ile RAM dostu küçültme
- **DEM önizleme** — matplotlib `terrain` colormap ile koyu temalı

---

## Bellek Yönetimi

KH-9 görüntüleri ~60 000 × 33 000 piksel boyutundadır (~2 GB/kare).
Pipeline'da bellek tasarrufu için:

| Adım | Yöntem |
|------|--------|
| Önizleme | `rasterio out_shape` ile doğrudan küçük okuma |
| Extract pencere kırpma | Kullanıcı köşe seçimi + `MAX_PX=6000` sınırı |
| Filtre sonrası | `del` ile kaynak array hemen serbest bırakılır |

---

## Dosya Yapısı

```
python/
├── app.py                  # Streamlit arayüzü
├── pipeline_runner.py      # Köprü katmanı
├── requirements.txt
├── logo/
│   └── logo.png            # (opsiyonel) header logosu
├── 1_stitch/
│   └── sti_stitch.py
├── 2_extract/
│   ├── ext_read_sort.py
│   ├── ext_filter_images.py
│   ├── ext_init_bundle.py
│   ├── ext_stereo_rect.py
│   ├── ext_windows.py
│   └── ext_disparity.py
├── 3_georef/               # şimdilik boş; georef kodu shared/geo_optimize.py'de
├── 4_rasterize/
│   └── ras_export.py
├── shared/
│   ├── utils.py            # make_rot_mat, triangulate, absor, RANSAC, get_files
│   ├── geo_optimize.py     # geo_init_trans, geo_opti_trans, ll2utm, ...
│   ├── estimate_transform_ransac.py
│   └── grid2grid.py
└── tests/
    └── integration_test_stitch.py
```

---

## Bilinen Sınırlamalar

- Zenity yalnızca Linux/X11 ortamında çalışır. macOS/Windows için
  `tkinter` tabanlı alternatif gerekir.
- `MAX_PX=6000` sınırı ~16 GB RAM sistemler için optimize edilmiştir.
  Daha az RAM varsa değeri düşürün (`pipeline_runner.py`, `run_extract`).
- Georef adımı referans DEM ve en az 3 GCP gerektirir (ör. SRTM,
  Copernicus DEM).
- GCP eşleştirmesi, `TriangulatedPoints` sütunlarının disparite haritasındaki
  geçerli (NaN olmayan) pikselle aynı sırada olduğunu varsayar
  (`pipeline_runner.run_extract`); sütun sayısı tutmazsa eşleştirme yapılmaz.
- `get_ref_dem_fn` henüz bağlı değildir; referans DEM yükleyicisi
  `pipeline_runner`'da `None` geçilir.
- ICP hizalama için `open3d` gerekir; kurulu değilse atlanır (uyarı verir).
- Kararsız arazi maskesi (shapefile) için `pyshp` gerekir; `shapely` kuruluysa poligon testi hızlanır, yoksa saf numpy yoluna döner. Maske poligonları WGS84 (enlem/boylam) olmalıdır.
- Düz arazide (dejenere fundamental matris), kar/gölge/su üzerinde stereo
  eşleştirme başarısız olabilir (orijinal MATLAB kısıtlarından miras).

---

## Katkı

[github.com/Ksatura/heximap](https://github.com/Ksatura/heximap)
