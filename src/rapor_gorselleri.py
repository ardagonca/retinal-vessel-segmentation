"""Rapor görselleri: Grup 7 raporundaki gibi ince siyah çerçeveli tablo ızgarası (başlık hücresi + görsel hücresi).
Kullanım (src/ içinden): python rapor_gorselleri.py  ->  outputs/rapor_gorselleri/s01_... s10_...

Hiçbir segmentasyon yöntemi yeniden çalıştırılmaz: maskeler outputs/masks, Frangi/black-hat/morfoloji ara adımları
outputs/figures/<senaryo>_<id> klasöründen, metrikler results.csv'den okunur. Sadece cv2 ile anında hesaplanan
gösterimler (renk kanalları, histogram, kontrast, blur, Sobel/Laplacian/Canny) burada üretilir.
Ana örnek = config.VIS_ORNEKLER[0]; değiştirince önce: python run_all.py --ornek <id> --kume <ayar|test>"""
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Patch

import config
import io_utils as io
import preprocess as pp
import visualize as vz   # ortak yardımcılar: ornek, rgb, load_pred, load_results

plt.rcParams.update({"font.family": "serif", "font.size": 8,
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
OUT = config.OUT_DIR / "rapor_gorselleri"
CIZGI = 0.8                  # hücre çerçevesi (pt)
PAY = 0.03                   # sayfa kenarındaki çerçeve kesilmesin diye dış boşluk (inç)
A = config.VIS_ORNEKLER[0]   # ana örnek
YONTEMLER = ["S1", "S2", "S3", "S4", "S6", "S8"]


# ---------------- Tablo ızgarası ----------------

def _cerceve(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(CIZGI)
        s.set_color("black")


def _bant_h(metinler):
    """Başlık/alt bilgi bandının yüksekliği en uzun (en çok satırlı) metne göre."""
    satir = max((m.count("\n") + 1 for m in metinler if m), default=0)
    return 0 if satir == 0 else 0.07 + 0.14 * satir


def tablo(satirlar, ad, lejant=None, not_=None):
    """satirlar: hücre listelerinin listesi. Hücre: {'b': başlık, 'img': dizi | 'ciz': f(ax), 'alt': alt metin} veya None (boş).
    Her satırın görsel yüksekliği ilk görüntünün oranından gelir; çizim satırlarında 0.62."""
    ncols = max(len(r) for r in satirlar)
    w = (vz.GENISLIK - 2 * PAY) / ncols
    bantlar = []   # (satır no, tür, yükseklik)
    for i, r in enumerate(satirlar):
        hucre = [c for c in r if c]
        img = next((c["img"] for c in hucre if "img" in c), None)
        oran = img.shape[0] / img.shape[1] if img is not None else 0.62
        for tur, h in (("b", _bant_h([c.get("b") for c in hucre])), ("img", w * oran),
                       ("alt", _bant_h([c.get("alt") for c in hucre]))):
            if h:
                bantlar.append((i, tur, h))
    alt_h = (0.3 if lejant else 0) + (0.2 if not_ else 0)
    toplam = sum(h for *_, h in bantlar) + alt_h + 2 * PAY
    fig = plt.figure(figsize=(vz.GENISLIK, toplam))
    gs = fig.add_gridspec(len(bantlar), ncols, height_ratios=[h for *_, h in bantlar], hspace=0, wspace=0,
                          left=PAY / vz.GENISLIK, right=1 - PAY / vz.GENISLIK,
                          top=1 - PAY / toplam, bottom=(PAY + alt_h) / toplam)
    for j, (i, tur, _) in enumerate(bantlar):
        for k, c in enumerate(satirlar[i]):
            if not c:
                continue
            ax = fig.add_subplot(gs[j, k])
            _cerceve(ax)
            if tur in ("b", "alt"):
                ax.text(0.5, 0.5, c.get(tur, ""), ha="center", va="center", transform=ax.transAxes,
                        fontsize=8 if tur == "b" else 7, linespacing=1.15)
            elif "img" in c:
                im = c["img"]
                ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255, aspect="auto",
                          interpolation="nearest" if im.shape[0] <= 200 else "antialiased")   # kırpmalar pikselli görünsün
            else:
                ic = ax.inset_axes([0.17, 0.21, 0.79, 0.72])
                ic.tick_params(labelsize=6, width=0.5, length=2)
                for s in ic.spines.values():
                    s.set_linewidth(0.5)
                c["ciz"](ic)
    if lejant:
        fig.legend(handles=lejant, loc="lower center", ncol=len(lejant), frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, (PAY + (0.2 if not_ else 0)) / toplam))
    if not_:
        fig.text(0.5, PAY / toplam, not_, ha="center", va="bottom", fontsize=7, style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{ad}.png"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")   # Türkçe karakter eksikse sessizce kare basmasın
        fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print("kaydedildi:", path)


# ---------------- Veri yardımcıları ----------------

def veri(img_id):
    s = vz.ornek(img_id)
    gt = io.read_mask(s["manual"]) if s["manual"] else None
    return io.read_image(s["image"]), io.read_mask(s["fov"]), gt


def kume(img_id):
    return next((k for k, ids in config.SPLIT_IDS.items() if img_id in ids), "gorsel")


def ara(senaryo, img_id, adim):
    """run_all.py --ornek'in kaydettiği ara adım (gri). scikit-image gerektiren adımlar yeniden hesaplanmaz."""
    path = config.FIG_OUT / f"{senaryo}_{img_id}" / f"{adim}.png"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce: python run_all.py --ornek {img_id} --kume {kume(img_id)}")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def ger(img, fov, yuzdelik=99.5):
    """Gösterim için kontrast germe: FOV içi yüzdeliği 255'e eşler, FOV dışını siyah yapar."""
    ust = max(np.percentile(img[fov > 0], yuzdelik), 1e-6)
    out = np.clip(img.astype(np.float32) / ust * 255, 0, 255).astype(np.uint8)
    out[fov == 0] = 0
    return out


def pencere(gt, green, fov, boyut):
    """Referansta damar yoğunluğu en yüksek, optik diski (en parlak %0.5) içermeyen boyut×boyut pencere."""
    kutu = lambda m: cv2.boxFilter(m.astype(np.float32), -1, (boyut, boyut), normalize=False)
    parlak = (green >= np.percentile(green[fov > 0], 99.5)) & (fov > 0)
    skor = kutu(gt > 0) - 1e6 * kutu(parlak) - 1e6 * kutu(fov == 0)
    r = boyut // 2
    skor[:r], skor[-r:], skor[:, :r], skor[:, -r:] = -1e9, -1e9, -1e9, -1e9   # pencere görüntüden taşmasın
    y, x = np.unravel_index(np.argmax(skor), skor.shape)
    return slice(y - r, y - r + boyut), slice(x - r, x - r + boyut)


_RES = None


def dice(sen, img_id):
    global _RES
    _RES = vz.load_results() if _RES is None else _RES
    return _RES[(_RES.senaryo == sen) & (_RES.id == img_id)].dice.iloc[0]


def dice_test(sen):
    """Test kümesi (31-40) ortalama ± std."""
    dice(sen, A)   # _RES'i yükle
    d = _RES[(_RES.kume == "test") & (_RES.senaryo == sen)].dice
    return f"{d.mean():.3f} ± {d.std():.3f}"


def hist(img, fov):
    return cv2.calcHist([img], [0], fov, [256], [0, 256]).ravel() / 1000


def hist_ciz(ax, egriler, ylabel=True):
    """egriler: [(histogram, renk, etiket, çizgi stili)]"""
    for h, renk, et, ls in egriler:
        ax.plot(h, color=renk, lw=0.8, ls=ls, label=et)
    ax.set_xlim(0, 255)
    ax.set_ylim(0)
    ax.set_xlabel("Yoğunluk", fontsize=6.5, labelpad=1)
    if ylabel:
        ax.set_ylabel("Piksel (×10³)", fontsize=6.5, labelpad=1)
    if any(et for _, _, et, _ in egriler):
        ax.legend(fontsize=6, frameon=False, handlelength=1.5)


# ---------------- Şekiller ----------------

def s01_veri_seti():
    satirlar = []
    for img_id in config.VIS_ORNEKLER[:2]:
        bgr, fov, gt = veri(img_id)
        satirlar.append([{"b": f"Orijinal ({img_id}, {kume(img_id)} kümesi)", "img": vz.rgb(bgr)},
                         {"b": "Yeşil Kanal", "img": pp.green_channel(bgr)},
                         {"b": "FOV Maskesi", "img": fov},
                         {"b": "Referans (el çizimi)", "img": gt}])
    tablo(satirlar, "s01_veri_seti")


def s02_renk_kanallari():
    bgr, _, _ = veri(A)
    tablo([[{"b": "Orijinal", "img": vz.rgb(bgr)}] +
           [{"b": b, "img": pp.channel(bgr, k)} for b, k in
            (("Kırmızı Kanal", "kirmizi"), ("Yeşil Kanal", "yesil"), ("Mavi Kanal", "mavi"), ("Gri Ton", "gri"))]],
          "s02_renk_kanallari")


def s03_histogram():
    bgr, fov, _ = veri(A)
    rgb_egri = [(hist(bgr[:, :, i], fov), r, et, "-") for i, r, et in
                ((2, "#c00000", "Kırmızı"), (1, "#008000", "Yeşil"), (0, "#0040c0", "Mavi"))]
    gri_egri = [(hist(pp.channel(bgr, "gri"), fov), "black", "Gri ton", "-"),
                (hist(pp.green_channel(bgr), fov), "#008000", "Yeşil kanal", "--")]
    tablo([[{"b": "RGB Histogramı (FOV içi)", "ciz": lambda ax: hist_ciz(ax, rgb_egri)},
            {"b": "Gri Ton / Yeşil Kanal Histogramı (FOV içi)", "ciz": lambda ax: hist_ciz(ax, gri_egri)}]],
          "s03_histogram")


def s04_kontrast():
    bgr, fov, _ = veri(A)
    p = config.S1
    g = pp.green_channel(bgr)
    goruntuler = [("Yeşil Kanal", g), ("Histogram Eşitleme", cv2.equalizeHist(g)),
                  (f"CLAHE (clip {p['clahe_clip']}, {p['clahe_tile']}×{p['clahe_tile']})",
                   pp.clahe(g, p["clahe_clip"], p["clahe_tile"]))]
    tablo([[{"b": b, "img": im} for b, im in goruntuler],
           [{"ciz": lambda ax, im=im, i=i: hist_ciz(ax, [(hist(im, fov), "0.2", None, "-")], ylabel=i == 0)}
            for i, (_, im) in enumerate(goruntuler)]],
          "s04_kontrast")


def s05_blur():
    bgr, fov, gt = veri(A)
    p = config.S1
    k = p["blur_ksize"]
    enh = pp.clahe(pp.green_channel(bgr), p["clahe_clip"], p["clahe_tile"])
    filtreler = [("CLAHE Sonrası", enh), (f"Gaussian Blur ({k}×{k})", pp.smooth(enh, "gaussian", k)),
                 (f"Median Blur ({k})", pp.smooth(enh, "median", k)),
                 (f"Bilateral ({k}, 75, 75)", pp.smooth(enh, "bilateral", k))]   # preprocess.smooth ile aynı parametre
    ys, xs = pencere(gt, pp.green_channel(bgr), fov, 100)
    ust = []
    for i, (b, im) in enumerate(filtreler):
        if i == 0:   # yakınlaştırılan bölgeyi göster
            im = cv2.rectangle(cv2.cvtColor(im, cv2.COLOR_GRAY2RGB), (xs.start, ys.start), (xs.stop, ys.stop),
                               config.HATA_RENKLERI[config.HATA_PALETI]["FP"], 3)
        ust.append({"b": b, "img": im})
    tablo([ust, [{"img": im[ys, xs]} for _, im in filtreler]],
          "s05_blur", not_="Alt satır: ilk görüntüde işaretli 100×100 px bölgenin yakınlaştırması.")


def s06_esik_turleri():
    _, fov, _ = veri(A)
    p, e = config.S2, config.S7_ESIK
    bs, c = p["adapt_block"], p["adapt_c"]
    bh = {"b": "Black-hat Haritası", "img": ger(ara("S2", A, "03_blackhat"), fov),
          "alt": f"Girdi (S2, {p['bh_ksize']}×{p['bh_ksize']} elips)\nkontrast gerilmiş"}

    def h(ad, baslik):
        s = f"S7_{ad}"
        return {"b": baslik, "img": vz.load_pred(s, A), "alt": f"Bu görüntü: Dice {dice(s, A):.3f}\nTest (31–40): {dice_test(s)}"}

    tablo([[bh, h("binary", f"Binary (sabit, T = {e['binary']['binary_esik']})"), h("otsu", "Otsu (FOV içi)")],
           [h("adaptive_mean", f"Adaptive Mean ({bs}×{bs}, C = {c})"),
            h("adaptive_gauss", f"Adaptive Gaussian ({bs}×{bs}, C = {c})"), None]],
          "s06_esik_turleri")


def s07_gradyan():
    bgr, fov, _ = veri(A)
    p = config.S3
    enh = pp.clahe(pp.green_channel(bgr), p["clahe_clip"], p["clahe_tile"])
    enh[fov == 0] = int(np.median(enh[fov > 0]))   # S3/S8 ile aynı: FOV sınırı en güçlü kenar olmasın
    blur = pp.gaussian(enh, p["blur_ksize"])
    gx = np.abs(cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
    lap = np.clip(cv2.Laplacian(blur, cv2.CV_32F, ksize=config.S8["lap_ksize"]), 0, None)   # S8: koyu çizgi = pozitif
    canny = cv2.Canny(blur, p["canny_low"], p["canny_high"])
    canny[fov == 0] = 0
    tablo([[{"b": "Sobel X (3×3)", "img": ger(gx, fov)}, {"b": "Sobel Y (3×3)", "img": ger(gy, fov)},
            {"b": "Sobel Büyüklüğü", "img": ger(cv2.magnitude(gx, gy), fov)}],
           [{"b": f"Laplacian ({config.S8['lap_ksize']}×{config.S8['lap_ksize']})", "img": ger(lap, fov)},
            {"b": f"Canny ({p['canny_low']}, {p['canny_high']})", "img": canny}, None]],
          "s07_gradyan", not_="Sobel ve Laplacian haritaları gösterim için kontrast gerilmiştir.")


def s08_morfoloji():
    bgr, fov, gt = veri(A)
    p, renk = config.S1, config.HATA_RENKLERI[config.HATA_PALETI]
    ys, xs = pencere(gt, pp.green_channel(bgr), fov, 150)
    esik, acma, kapama, son = (ara("S1", A, a)[ys, xs] for a in ("05_otsu", "06_acma", "07_kapama", "08_son"))
    bh = ger(ara("S2", A, "03_blackhat"), fov)[ys, xs]

    def fark(once, sonra):
        out = np.zeros((*once.shape, 3), np.uint8)
        out[(once > 0) & (sonra > 0)] = 110
        out[(once > 0) & (sonra == 0)] = renk["FP"]
        out[(once == 0) & (sonra > 0)] = renk["FN"]
        return out

    ko, kk, bk = p["open_ksize"], p["close_ksize"], config.S2["bh_ksize"]
    lejant = [Patch(facecolor=np.array(c) / 255, edgecolor="black", lw=0.5, label=et) for c, et in
              (((110,) * 3, "Değişmeyen"), (renk["FP"], "Silinen piksel"), (renk["FN"], "Eklenen piksel"))]
    tablo([[{"b": "Eşik Sonucu (Otsu)", "img": esik}, {"b": f"Açma ({ko}×{ko})", "img": acma},
            {"b": f"Kapama ({kk}×{kk})", "img": kapama},
            {"b": f"Küçük Bileşen Silme\n(< {p['min_area']} px)", "img": son},
            {"b": f"Black-hat Çıktısı\n({bk}×{bk} elips)", "img": bh}],
           [None, {"b": "Fark: Eşik → Açma", "img": fark(esik, acma)},
            {"b": "Fark: Açma → Kapama", "img": fark(acma, kapama)},
            {"b": "Fark: Kapama → Silme", "img": fark(kapama, son)}, None]],
          "s08_morfoloji", lejant=lejant, not_="Tüm hücreler 150×150 px kırpmadır (S1 ara adımları, black-hat: S2).")


def s09_frangi():
    _, fov, _ = veri(A)
    p = config.S4
    sig = ", ".join(map(str, p["sigmas"]))
    tablo([[{"b": f"Yeşil + CLAHE\n(clip {p['clahe_clip']}, {p['clahe_tile']}×{p['clahe_tile']})", "img": ara("S4", A, "02_clahe")},
            {"b": f"Frangi Yanıtı\n(σ = {sig})", "img": ara("S4", A, "03_frangi")},
            {"b": "Eşik Sonrası\n(Otsu, FOV içi)", "img": ara("S4", A, "04_otsu")},
            {"b": f"Son Maske (S4)\nDice {dice('S4', A):.3f}", "img": ara("S4", A, "05_son")}]],
          "s09_frangi")


def s10_senaryo_karsilastirma():
    """Test kümesinden en kolay ve en zor görüntü (gösterilen yöntemlerin ortalama Dice'ına göre); 8 hücre 4+4 satıra bölünür."""
    dice(YONTEMLER[0], A)   # _RES'i yükle
    t = _RES[(_RES.kume == "test") & _RES.senaryo.isin(YONTEMLER)].groupby("id").dice.mean()
    satirlar = []
    for img_id, etiket in ((t.idxmax(), "en yüksek ort. Dice"), (t.idxmin(), "en düşük ort. Dice")):
        bgr, _, gt = veri(img_id)
        hucreler = [{"b": f"Orijinal ({img_id})\n{etiket}", "img": vz.rgb(bgr)},
                    {"b": "Referans\n(el çizimi)", "img": gt}]
        hucreler += [{"b": f"{config.SENARYO_AD[s].split(' (')[0]}\nDice {dice(s, img_id):.3f}",
                      "img": vz.load_pred(s, img_id)} for s in YONTEMLER]
        satirlar += [hucreler[:4], hucreler[4:]]
    tablo(satirlar, "s10_senaryo_karsilastirma")


if __name__ == "__main__":
    yazi = fm.findfont(fm.FontProperties(family="serif"))
    print("font:", yazi)
    for f in (s01_veri_seti, s02_renk_kanallari, s03_histogram, s04_kontrast, s05_blur, s06_esik_turleri,
              s07_gradyan, s08_morfoloji, s09_frangi, s10_senaryo_karsilastirma):
        f()
