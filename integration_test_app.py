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
