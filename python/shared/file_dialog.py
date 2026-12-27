"""
file_dialog.py — yerel dosya/klasör seçici (Streamlit'ten bağımsız, test edilebilir).

Arka uç önceliği:
  1. zenity  (Linux/GNOME; PATH'te varsa)
  2. tkinter (Windows, macOS ve zenity'siz Linux; ayrı süreçte çalıştırılır)

Yalnızca Streamlit sunucusu kullanıcının kendi makinesinde çalışıyorsa anlamlıdır
(yerel pencere açar). Uzak sunucuda yolu elle yazın.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

_TK_SCRIPT = r"""
import sys
import tkinter as tk
from tkinter import filedialog

folder_only = sys.argv[1] == "1"
start = sys.argv[2] or None
root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
if folder_only:
    p = filedialog.askdirectory(title="Klasör Seç", initialdir=start)
else:
    p = filedialog.askopenfilename(
        title="Dosya Seç", initialdir=start,
        filetypes=[("GeoTIFF", "*.tif *.tiff *.TIF *.TIFF"),
                   ("Shapefile", "*.shp"),
                   ("Tüm dosyalar", "*.*")])
print(p or "")
"""

NO_BACKEND_MESSAGE = (
    "Dosya seçici bulunamadı. Linux'ta `sudo apt install zenity` (veya "
    "`python3-tk`), Windows/macOS'ta Python'un tkinter modülü gerekir. "
    "Şimdilik yolu elle yazabilirsiniz."
)


def build_dialog_command(folder_only: bool = False, start_dir: str = "", *,
                         which=shutil.which, has_tkinter: bool | None = None):
    """(komut, arka_uç) döndürür; arka uç 'zenity' | 'tkinter' | None."""
    if has_tkinter is None:
        has_tkinter = importlib.util.find_spec("tkinter") is not None
    start = start_dir if start_dir and Path(start_dir).exists() else ""

    if which("zenity"):
        if folder_only:
            cmd = ["zenity", "--file-selection", "--directory",
                   "--title=Klasör Seç"]
        else:
            cmd = ["zenity", "--file-selection", "--title=Dosya Seç",
                   "--file-filter=GeoTIFF | *.tif *.tiff *.TIF *.TIFF",
                   "--file-filter=Shapefile | *.shp",
                   "--file-filter=Tüm dosyalar | *"]
        if start:
            cmd.append(f"--filename={start.rstrip('/')}/")
        cmd.append("--modal")
        return cmd, "zenity"

    if has_tkinter:
        return ([sys.executable, "-c", _TK_SCRIPT,
                 "1" if folder_only else "0", start], "tkinter")

    return None, None


def run_file_dialog(folder_only: bool = False, start_dir: str = "",
                    timeout: int = 300, has_tkinter: bool | None = None):
    """
    Dosya/klasör seçiciyi çalıştırır (bloklar; thread'den çağırın).

    Döndürür: (seçilen_yol, hata_mesajı)
      - seçim yapıldı : ("/yol", "")
      - iptal         : ("", "")
      - hata          : ("", "açıklama")   ← eskiden sessizce yutuluyordu
    """
    cmd, backend = build_dialog_command(folder_only, start_dir,
                                        has_tkinter=has_tkinter)
    if cmd is None:
        return "", NO_BACKEND_MESSAGE

    env = os.environ.copy()
    if sys.platform.startswith("linux"):
        env.setdefault("DISPLAY", ":0")

    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "", "Dosya seçici zaman aşımına uğradı."
    except OSError as exc:
        return "", f"Dosya seçici başlatılamadı ({backend}): {exc}"

    out = r.stdout.strip()
    if r.returncode == 0:
        return out, ""
    err = r.stderr.strip()
    if backend == "zenity" and r.returncode == 1 and not err:
        return "", ""                         # kullanıcı iptal etti
    return "", (f"Dosya seçici hata verdi ({backend}, kod {r.returncode}): "
                f"{err[:300] or 'ayrıntı yok'}")
