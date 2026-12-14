"""Sunum slayt görselleri (16:9, 1920×1080). Rapor görsellerinden (rapor_gorselleri.py) ayrıdır.
Kullanım (proje kökünden): python src/sunum_gorselleri.py   |   tek slayt: python src/sunum_gorselleri.py --slayt 05
Sayılar results.csv'nin TEST kümesinden (31-40), maskeler outputs/masks ve ara adımlar outputs/figures'tan okunur."""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 'python src/sunum_gorselleri.py' kökten çalışsın

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config
import io_utils as io
import preprocess as pp
import rapor_gorselleri as rg   # veri, ara, ger, A ve results.csv önbelleği
import visualize as vz

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Segoe UI", "DejaVu Sans"]})
OUT = config.OUT_DIR / "sunum_gorselleri"
W, H, DPI = 1920, 1080, 100
YAZI, KOYU, ACIK = "#222222", "#555555", "#e9ecef"
A = rg.A


def px(n):
    """Piksel cinsinden yazı boyutu -> punto (DPI 100'de 1 pt = 100/72 px)."""
    return n * 72 / DPI


EN_KUCUK = px(28)   # arka sıradan okunabilen en küçük yazı


# ---------------- Ortak yardımcılar (koordinatlar piksel, sol üst köşe = 0,0) ----------------

def slayt(baslik):
    assert len(baslik.split()) <= 6, f"Başlık 6 kelimeyi aşıyor: {baslik}"
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    fig.text(80 / W, 1 - 70 / H, baslik, fontsize=px(60), weight="bold", color=YAZI, va="top")
    return fig


def yaz(fig, x, y, metin, boyut=32, **kw):
    assert boyut >= 28, "Slaytta 28 px'ten küçük yazı olmaz"
    kw = {"ha": "center", "va": "center", "color": YAZI, **kw}
    return fig.text(x / W, 1 - y / H, metin, fontsize=px(boyut), **kw)


def eksen(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def resim(fig, img, x, y, w, h, yaricap=0.06):
    """Görseli (x, y, w, h) kutusuna oranını koruyarak, yuvarlak köşeli yerleştirir."""
    ax = eksen(fig, x, y, w, h)
    ax.axis("off")
    im = ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255, interpolation="antialiased")
    ih, iw = img.shape[:2]
    kose = FancyBboxPatch((-0.5, -0.5), iw, ih, boxstyle=f"round,pad=0,rounding_size={yaricap * min(ih, iw)}",
                          transform=ax.transData)
    im.set_clip_path(kose)
    return ax


def kutu(fig, x, y, w, h, renk, cizgi=None, lw=0, yuvarlak=0.012):
    fig.patches.append(FancyBboxPatch((x / W, 1 - (y + h) / H), w / W, h / H, transform=fig.transFigure,
                                      boxstyle=f"round,pad=0,rounding_size={yuvarlak}", facecolor=renk,
                                      edgecolor=cizgi or "none", linewidth=lw, mutation_aspect=W / H))


def ok(fig, x0, y0, x1, y1, lw=6):
    fig.patches.append(FancyArrowPatch((x0 / W, 1 - y0 / H), (x1 / W, 1 - y1 / H), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=px(60), linewidth=lw, color=KOYU))


def kaydet(fig, ad):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{ad}.png"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")   # Türkçe karakter eksikse kare basmasın
        fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("kaydedildi:", path)


def test_dice(sen):
    rg.dice_test(sen)   # results.csv önbelleğini yükle
    return rg._RES[(rg._RES.kume == "test") & (rg._RES.senaryo == sen)].dice.mean()


# ---------------- Slaytlar ----------------

def s01_problem():
    fig = slayt("Damarları görüntüden ayırmak")
    bgr, _, gt = rg.veri(A)
    resim(fig, vz.rgb(bgr), 160, 200, 680, 700)
    resim(fig, gt, 1080, 200, 680, 700)
    ok(fig, 860, 550, 1060, 550, lw=8)
    yaz(fig, 500, 960, "Fundus fotoğrafı", 40)
    yaz(fig, 1420, 960, "Damar maskesi (uzman çizimi)", 40)
    kaydet(fig, "01_problem")


def s02_veri_seti():
    fig = slayt("DRIVE veri seti")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # 'gorsel' kümesinin referans uyarısı burada gereksiz
        kumeler = {k: [s["id"] for s in io.list_samples(k)] for k in ("gorsel", "ayar", "test")}
    toplam = sum(len(v) for v in kumeler.values())
    h, w = rg.veri(A)[0].shape[:2]
    yaz(fig, 80, 165, f"{toplam} görüntü  ·  {h}×{w} piksel  ·  uzman damar maskesi", 40, ha="left", color=KOYU)

    renk = {"gorsel": "#ced4da", "ayar": "#6c757d", "test": "#212529"}   # nötr: yöntem renkleriyle karışmasın
    etiket = {"gorsel": "Referanssız (kullanılmadı)", "ayar": "Ayar", "test": "Test"}
    ornekler = [(k, kumeler[k][i]) for k in ("ayar", "test") for i in (0, len(kumeler[k]) // 2)]
    for i, (k, img_id) in enumerate(ornekler):
        x = 110 + i * 440
        resim(fig, vz.rgb(rg.veri(img_id)[0]), x, 240, 380, 390)
        kutu(fig, x + 40, 645, 300, 14, renk[k], yuvarlak=0)
        yaz(fig, x + 190, 690, f"#{img_id}  ·  {etiket[k].lower()}", 32, color=KOYU)

    # Bölme çubuğu: genişlik görüntü sayısıyla orantılı
    x, bas, gen = 110, 800, 1700
    for k in ("gorsel", "ayar", "test"):
        n, ids = len(kumeler[k]), sorted(kumeler[k], key=int)
        g = gen * n / toplam
        kutu(fig, x + 4, bas, g - 8, 120, renk[k])
        yaz(fig, x + g / 2, bas + 60, f"{etiket[k]}  {ids[0]}–{ids[-1]}", 36,
            color="white" if k != "gorsel" else YAZI, weight="bold")
        x += g
    yaz(fig, 110, 975, "Parametreler sadece ayar kümesinde seçildi; tüm sayılar test kümesinden.", 32,
        ha="left", color=KOYU)
    kaydet(fig, "02_veri_seti")


def s03_akis():
    fig = slayt("Ortak işlem hattı")
    _, fov, _ = rg.veri(A)
    son = rg.ara("S6", A, "06_son")   # S6 tüm adımları sırayla içerir
    renkli = vz.overlay(vz.rgb(rg.veri(A)[0]), son, tuple(int(config.SENARYO_RENK["S6"][i:i + 2], 16) for i in (1, 3, 5)), 0.85)
    adimlar = [("Yeşil kanal", rg.ara("S6", A, "01_yesil")), ("CLAHE", rg.ara("S6", A, "02_clahe")),
               ("Bulanıklaştırma", rg.ara("S6", A, "03_median")),
               ("Damar\nvurgulama", rg.ger(rg.ara("S6", A, "04_frangi"), fov)),
               ("Eşik", rg.ara("S6", A, "05_esik")), ("Morfoloji", son), ("Maske", renkli)]
    n, bosluk, x0 = len(adimlar), 50, 40
    g = (W - 2 * x0 - (n - 1) * bosluk) / n
    for i, (ad, img) in enumerate(adimlar):
        x = x0 + i * (g + bosluk)
        kutu(fig, x, 380, g, 130, ACIK)
        yaz(fig, x + g / 2, 445, ad, 32, weight="bold", linespacing=1.0)
        resim(fig, img, x, 550, g, g * img.shape[0] / img.shape[1])
        if i < n - 1:
            ok(fig, x + g + 4, 445, x + g + bosluk - 4, 445, lw=4)
    yaz(fig, W / 2, 880, "Örnek: S6 (median + Frangi) ara adımları", 32, color=KOYU)
    kaydet(fig, "03_akis")


def s04_neden_yesil():
    fig = slayt("Neden yeşil kanal?")
    bgr, fov, gt = rg.veri(A)
    kanallar = [("Kırmızı", "kirmizi"), ("Yeşil", "yesil"), ("Mavi", "mavi")]
    # Damar–zemin kontrastı: FOV içinde zemin ortalaması - damar ortalaması (referans maskeye göre)
    fark = {k: pp.channel(bgr, k)[(fov > 0) & (gt == 0)].mean() - pp.channel(bgr, k)[(fov > 0) & (gt > 0)].mean()
            for _, k in kanallar}
    assert max(fark, key=fark.get) == "yesil", f"Yeşil kanal en yüksek kontrastlı değil: {fark}"
    for i, (ad, k) in enumerate(kanallar):
        x = 110 + i * 590
        if k == "yesil":
            kutu(fig, x - 20, 200, 560, 740, "none", cizgi="#2e7d32", lw=8)
        resim(fig, pp.channel(bgr, k), x, 220, 520, 540)
        yaz(fig, x + 260, 815, f"{ad} kanal", 40, weight="bold" if k == "yesil" else "normal")
        yaz(fig, x + 260, 880, f"Damar–zemin farkı: {fark[k]:.0f}", 32, color=KOYU)
    yaz(fig, W / 2, 1010, "Damar kontrastı en yüksek: yeşil kanal", 36, color="#2e7d32", weight="bold")
    kaydet(fig, "04_neden_yesil")


def s05_clahe():
    fig = slayt("CLAHE damarları belirginleştirir")
    bgr, fov, _ = rg.veri(A)
    p = config.S2
    g = pp.green_channel(bgr)
    c = pp.clahe(g, p["clahe_clip"], p["clahe_tile"])
    w = g.shape[1] // 2
    bolunmus = np.hstack([g[:, :w], c[:, w:]])
    bolunmus[:, w - 2:w + 2] = 255   # ayırma çizgisi
    resim(fig, bolunmus, 80, 200, 820, 800)
    yaz(fig, 290, 175, "CLAHE yok", 36, weight="bold")
    yaz(fig, 690, 175, "CLAHE", 36, weight="bold")

    # Dice farkı: S5 deneyi, S2 tabanında sadece kontrast adımı kapatılıyor
    once, sonra = test_dice("S5_S2_kontrast_yok"), test_dice("S2")
    ax = eksen(fig, 1080, 260, 720, 600)
    renk = config.SENARYO_RENK["S2"]
    bars = ax.bar(["CLAHE yok", "CLAHE"], [once, sonra], color=["white", renk], edgecolor=renk, linewidth=4,
                  hatch=["//", ""], width=0.6)
    for b, v in zip(bars, (once, sonra)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom",
                fontsize=px(40), weight="bold", color=YAZI)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=px(36), length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    yaz(fig, 1440, 215, f"Ortalama Dice  ({sonra - once:+.3f})", 40, weight="bold")
    yaz(fig, 1440, 975, "S2 black-hat, test 31–40", 32, color=KOYU)
    kaydet(fig, "05_clahe")


SLAYTLAR = {"01": s01_problem, "02": s02_veri_seti, "03": s03_akis, "04": s04_neden_yesil, "05": s05_clahe}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slayt", choices=list(SLAYTLAR), help="tek slayt üret, ör. 05")
    a = ap.parse_args()
    for f in ([SLAYTLAR[a.slayt]] if a.slayt else SLAYTLAR.values()):
        f()
