"""
integration_test_app.py — Streamlit arayüzünü (python/app.py) başsız çalıştırır.

Streamlit'in AppTest çerçevesiyle gerçek app.py yürütülür; dosya seçici (zenity/tkinter)
sahte bir fonksiyonla değiştirilir. Doğruladıkları:
  - kenar çubuğunun en üstünde logo, ardından "Çalışma Klasörü" + "Klasör Seç" butonu
  - klasör seçici sonucu "Proje klasörü" alanına ulaşır
  - Stitch "sol GeoTIFF" seçici sonucu alana ulaşır ve sonraki rerun'larda GERİ DÖNMEZ
  - seçici hatası arayüzde görünür (eskiden sessizce yutuluyordu)

Streamlit kurulu değilse (CI) atlanır:
    HEXIMAP_CI=1 PYTHONPATH=. python -m pytest integration_test_app.py -q
"""

import os
import sys
import time
import warnings
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="streamlit kurulu değil")
from streamlit.testing.v1 import AppTest  # noqa: E402

PY_DIR = Path(__file__).resolve().parent / "python"


def _settle(at, predicate, tries=8, delay=1.2):
    """Dosya seçici thread'i + polling rerun'ı bitene kadar bekler."""
    for _ in range(tries):
        if predicate():
            return True
        time.sleep(delay)
        at.run()
    return predicate()


def test_app_file_pickers_and_sidebar(monkeypatch):
    monkeypatch.syspath_prepend(str(PY_DIR))
    monkeypatch.chdir(PY_DIR)
    warnings.simplefilter("ignore")

    import shared.file_dialog as fd

    def fake_dialog(folder_only=False, start_dir="", **kw):
        time.sleep(0.3)
        return ("/tmp/picked_folder" if folder_only else "/veri/DZB_001a.tif"), ""

    monkeypatch.setattr(fd, "run_file_dialog", fake_dialog)

    at = AppTest.from_file(str(PY_DIR / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]

    # 1) Kenar çubuğu: logo en üstte (150 px sınırlı, duyarlı), sonra Çalışma Klasörü
    sb = [m.value for m in at.sidebar.markdown]
    assert "hx-logo" in sb[0] and "data:image/png;base64" in sb[0], sb[0][:120]
    assert "Çalışma Klasörü" in sb[1], sb[1]
    assert any(b.key == "fbtn_work" for b in at.sidebar.button), "Klasör Seç butonu yok"
    assert at.sidebar.text_input(key="work_dir").value.endswith("heximap_project")

    # 2) Klasör seç → "Proje klasörü" güncellenir
    at.sidebar.button(key="fbtn_work").click().run()
    assert _settle(at, lambda: at.sidebar.text_input(key="work_dir").value
                   == "/tmp/picked_folder"), at.sidebar.text_input(key="work_dir").value

    # 3) Stitch sol dosya → alan güncellenir ve sonraki rerun'larda geri dönmez
    at.button(key="fbtn_l_0").click().run()
    assert _settle(at, lambda: at.text_input(key="finp_l_0").value
                   == "/veri/DZB_001a.tif"), at.text_input(key="finp_l_0").value
    at.run()
    at.run()
    assert at.text_input(key="finp_l_0").value == "/veri/DZB_001a.tif"

    # 4) Seçici hatası görünür olur
    monkeypatch.setattr(fd, "run_file_dialog",
                        lambda *a, **k: ("", "Dosya seçici bulunamadı (test)"))
    at.button(key="fbtn_r_0").click().run()
    assert _settle(at, lambda: any("bulunamadı" in w.value for w in at.warning))
    assert not at.exception, [e.value for e in at.exception]


def _ready_pair():
    return {
        "file_l": "/veri/DZB_001a.tif", "file_r": "/veri/DZB_001b.tif",
        "corners_l": [[10, 20], [900, 800]], "corners_r": [[12, 22], [905, 810]],
        "preview_l": None, "scale_l": 1.0, "preview_r": None, "scale_r": 1.0,
        "canvas_ver_l": 0, "canvas_ver_r": 0,
        # USGS köşe koordinatları (MATLAB iletişim kutusu değerleri)
        "corner_gcps": ["30.662", "82.274", "30.529", "83.506",
                        "28.409", "83.186", "28.542", "81.98"],
    }


def test_stitch_only_button(monkeypatch):
    """'Sadece Stitch'i Çalıştır': yalnızca ADIM 1 çalışır, .npz yolları listelenir,
    başarılı bir Stitch artık 'hata ile sonuçlandı' göstermez."""
    monkeypatch.syspath_prepend(str(PY_DIR))
    monkeypatch.chdir(PY_DIR)
    warnings.simplefilter("ignore")

    import pipeline_runner as pr
    calls = {"stitch": 0, "extract": 0}
    seen = {}

    def fake_stitch(params, log_cb=None, progress_cb=None):
        calls["stitch"] += 1
        seen.update(params)
        return pr.RunResult(success=True,
                            output={"npz_files": [Path("/veri/hex_001.npz")]})

    def fake_extract(*a, **k):
        calls["extract"] += 1
        raise AssertionError("Extract çağrılmamalıydı")

    monkeypatch.setattr(pr, "run_stitch", fake_stitch)
    monkeypatch.setattr(pr, "run_extract", fake_extract)

    # Eksik köşe → düğme devre dışı
    at = AppTest.from_file(str(PY_DIR / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.button(key="run_stitch_only").disabled, "hazır değilken etkin"

    # Hazır kare → etkin; tıklayınca yalnızca Stitch çalışır
    at = AppTest.from_file(str(PY_DIR / "app.py"), default_timeout=90)
    at.session_state["pairs"] = [_ready_pair()]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    btn = at.button(key="run_stitch_only")
    assert not btn.disabled, "hazırken devre dışı"
    btn.click().run()
    assert _settle(at, lambda: calls["stitch"] == 1 and bool(at.success))

    assert calls == {"stitch": 1, "extract": 0}, calls
    assert seen["corner_gcps"] == [30.662, 82.274, 30.529, 83.506,
                                   28.409, 83.186, 28.542, 81.98], seen["corner_gcps"]
    assert any("/veri/hex_001.npz" in c.value for c in at.code), \
        [c.value for c in at.code]
    assert any("Tamamlandı: stitch" in m.value for m in at.success), \
        [m.value for m in at.success]
    assert not any("hata ile sonuçlandı" in e.value for e in at.error)
    assert not at.exception, [e.value for e in at.exception]

    # Sonuç, sonraki sıradan rerun'da KAYBOLMAMALI (eski hata: sonuçlar çizilip
    # hemen ardından st.rerun() ile siliniyordu)
    at.run()
    assert any("/veri/hex_001.npz" in c.value for c in at.code), "sonuç rerun'da kayboldu"
    assert any("Tamamlandı: stitch" in m.value for m in at.success)


def test_corner_fields_gate_the_stitch_button(monkeypatch):
    """Köşe koordinatları girilmeden Stitch düğmesi etkinleşmez; 8 değer girilince etkinleşir."""
    monkeypatch.syspath_prepend(str(PY_DIR))
    monkeypatch.chdir(PY_DIR)
    warnings.simplefilter("ignore")

    pair = _ready_pair()
    pair["corner_gcps"] = [""] * 8
    at = AppTest.from_file(str(PY_DIR / "app.py"), default_timeout=90)
    at.session_state["pairs"] = [pair]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.button(key="run_stitch_only").disabled, "koordinatsız etkin"
    assert not any("✓ Kare 1 hazır" in m.value for m in at.success)

    vals = ["30.662", "82.274", "30.529", "83.506",
            "28.409", "83.186", "28.542", "81,98"]          # son değerde virgül
    for i, v in enumerate(vals):
        at.text_input(key=f"cg_0_{i}").set_value(v)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.button(key="run_stitch_only").disabled, "geçerli koordinatla devre dışı"
    assert any("✓ Kare 1 hazır" in m.value for m in at.success)

    # Yer değiştirmiş köşe (NW enlemi < SW enlemi) → hata, düğme devre dışı
    at.text_input(key="cg_0_0").set_value("20.0")
    at.run()
    assert at.button(key="run_stitch_only").disabled
    assert any("büyük olmalı" in e.value for e in at.error), [e.value for e in at.error]


def test_extract_only_button(monkeypatch):
    """'Sadece Extract'ı Çalıştır': yalnızca ADIM 2; 'Son Stitch çıktılarını kullan' çalışır."""
    monkeypatch.syspath_prepend(str(PY_DIR))
    monkeypatch.chdir(PY_DIR)
    warnings.simplefilter("ignore")

    import pipeline_runner as pr
    calls = {"stitch": 0, "extract": 0}
    seen = {}

    def fake_extract(params, log_cb=None, progress_cb=None):
        calls["extract"] += 1
        seen.update(params)
        return pr.RunResult(success=True, output={"win_obj": {}, "disp_l": {},
                                                  "triangulated": False})

    def fake_stitch(*a, **k):
        calls["stitch"] += 1
        raise AssertionError("Stitch çağrılmamalıydı")

    monkeypatch.setattr(pr, "run_extract", fake_extract)
    monkeypatch.setattr(pr, "run_stitch", fake_stitch)

    at = AppTest.from_file(str(PY_DIR / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.button(key="run_extract_only").disabled, ".npz yokken etkin"

    # Bir önceki Stitch çıktısı biliniyorsa: kısayol düğmesi alanı doldurur
    at.session_state["run_summary"] = {"status": "ok", "steps": ["stitch"], "full": False,
                                       "dem": None,
                                       "npz": ["/veri/f1.npz", "/veri/f2.npz"]}
    at.run()
    at.button(key="use_last_npz").click().run()
    assert at.text_area(key="hex_files_raw").value == "/veri/f1.npz\n/veri/f2.npz"
    assert not at.button(key="run_extract_only").disabled

    # Geçersiz pencere merkezi → hata, Extract çalışmaz
    at.text_input(key="window_center_raw").set_value("abc")
    at.run()
    at.button(key="run_extract_only").click().run()
    assert calls["extract"] == 0
    assert any("Pencere merkezi" in e.value for e in at.error), [e.value for e in at.error]

    # Geçerli merkez → (boylam, enlem) olarak iletilir
    at.text_input(key="window_center_raw").set_value("39.80, 34.10")
    at.run()
    at.button(key="run_extract_only").click().run()
    assert _settle(at, lambda: calls["extract"] == 1 and any(
        "Tamamlandı: extract" in m.value for m in at.success))
    assert calls == {"stitch": 0, "extract": 1}, calls
    assert [str(p) for p in seen["hex_files"]] == ["/veri/f1.npz", "/veri/f2.npz"]
    assert seen["window_center"] == (34.10, 39.80), seen["window_center"]
    # Triangülasyon yapılmadıysa sonuç alanında açık uyarı görünür
    assert any("3B triangülasyon yapılmadı" in w.value for w in at.warning), \
        [w.value for w in at.warning]
    assert not at.exception, [e.value for e in at.exception]
