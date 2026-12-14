"""Rapor/sunum şekilleri. Hiçbir şey yeniden hesaplanmaz: maskeler outputs/masks'tan,
metrikler results.csv'den okunur. Kullanım (proje kökünden): python -m src.visualize"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # hem 'python -m src.visualize' hem 'python visualize.py' çalışsın

import cv2
import matplotlib
matplotlib.use("Agg")                    # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import config
import io_utils as io

# Tüm şekillerde ortak stil. DejaVu Sans Türkçe karakterleri (ı, ş, ğ) eksiksiz içerir.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8})
GENISLIK = 6.3   # inç ≈ 16 cm, Word sayfa genişliği


# ---------------- Ortak yardımcılar ----------------

def ornek(img_id):
    """Numarası verilen görüntünün yollarını hangi kümede olursa olsun bulur."""
    for kume in config.SPLITS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # 'gorsel' kümesinin referans uyarısı burada gereksiz
            s = next((x for x in io.list_samples(kume) if x["id"] == img_id), None)
        if s:
            return s
    raise FileNotFoundError(f"{img_id} numaralı görüntü veri klasöründe yok.")


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_pred(senaryo, img_id):
    path = config.MASK_OUT / senaryo / f"{img_id}.png"
    if not path.exists():
        raise FileNotFoundError(f"Tahmin maskesi yok: {path}\nÖnce 'python run_all.py' çalıştırın.")
    return io.read_mask(path)


def load_results():
    if not config.RESULTS_CSV.exists():
        raise FileNotFoundError(f"{config.RESULTS_CSV} yok. Önce 'python run_all.py' çalıştırın.")
    return pd.read_csv(config.RESULTS_CSV, dtype={"id": str})


def plot_panel(images, titles, ncols=None, panel_h=None):
    """Görüntüleri ızgarada çizer. Tek kanallılar gri, 3 kanallılar RGB kabul edilir."""
    ncols = ncols or len(images)
    nrows = int(np.ceil(len(images) / ncols))
    panel_h = panel_h or GENISLIK / ncols * 1.1
    fig, axes = plt.subplots(nrows, ncols, figsize=(GENISLIK, panel_h * nrows), squeeze=False,
                             layout="constrained")   # boşluklar satır sayısından bağımsız kalsın
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, t in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(t)
    return fig, axes


def error_map(pred, gt, fov, palette=None):
    """TP/FP/FN'i renklendirir, TN ve FOV dışı siyah kalır. RGB uint8 döndürür."""
    renk = config.HATA_RENKLERI[palette or config.HATA_PALETI]
    p, g, f = pred > 0, gt > 0, fov > 0
    out = np.zeros((*pred.shape, 3), np.uint8)
    out[p & g & f] = renk["TP"]
    out[p & ~g & f] = renk["FP"]
    out[~p & g & f] = renk["FN"]
    return out


def hata_legend(fig, palette=None):
    renk = config.HATA_RENKLERI[palette or config.HATA_PALETI]
    etiket = {"TP": "Doğru damar (TP)", "FP": "Fazla damar (FP)", "FN": "Kaçan damar (FN)"}
    handles = [Patch(facecolor=np.array(renk[k]) / 255, edgecolor="black", label=etiket[k]) for k in etiket]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)


def overlay(img_rgb, mask, color, alpha=0.5):
    """Maske piksellerini verilen renkle yarı saydam boyar (cv2.addWeighted)."""
    renkli = img_rgb.copy()
    renkli[mask > 0] = color
    return cv2.addWeighted(renkli, alpha, img_rgb, 1 - alpha, 0)


def save_fig(fig, name):
    config.FIG_OUT.mkdir(parents=True, exist_ok=True)
    path = config.FIG_OUT / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("kaydedildi:", path)


# ---------------- Şekiller ----------------

def fig01_veri_seti():
    """Her satır: orijinal | FOV maskesi | referans damar maskesi."""
    imgs, titles = [], []
    for i in config.VIS_ORNEKLER:
        s = ornek(i)
        imgs += [rgb(io.read_image(s["image"])), io.read_mask(s["fov"]), io.read_mask(s["manual"])]
        titles += [f"Orijinal ({i})", "Görüş Alanı (FOV)", "Referans Damar Maskesi"]
    fig, _ = plot_panel(imgs, titles, ncols=3)
    save_fig(fig, "fig01_veri_seti")


def fig02_kanallar():
    """Kanal seçiminin gerekçesi: R, G, B kanalları yan yana."""
    bgr = io.read_image(ornek(config.VIS_ORNEKLER[0])["image"])
    fig, _ = plot_panel([rgb(bgr), bgr[:, :, 2], bgr[:, :, 1], bgr[:, :, 0]],
                        ["Orijinal (RGB)", "Kırmızı Kanal", "Yeşil Kanal", "Mavi Kanal"])
    fig.supxlabel("Yeşil kanalda damar / arka plan kontrastı en yüksektir; "
             "kırmızı kanal doygun, mavi kanal gürültülüdür.", style="italic", fontsize=8)
    save_fig(fig, "fig02_renk_kanallari")


def fig08_hata_haritasi(palette=None):
    """Her senaryo bir satır: orijinal | tahmin | referans | hata haritası."""
    i = config.VIS_ORNEKLER[0]
    s = ornek(i)
    img, gt, fov = rgb(io.read_image(s["image"])), io.read_mask(s["manual"]), io.read_mask(s["fov"])
    df = load_results()
    # S5 varyantları ön işleme deneyidir, ayrı yöntem değil; hata haritasına girmez
    senaryolar = sorted(p.name for p in config.MASK_OUT.iterdir() if p.is_dir() and not p.name.startswith("S5"))
    if not senaryolar:
        raise FileNotFoundError(f"{config.MASK_OUT} boş. Önce 'python run_all.py' çalıştırın.")

    imgs, titles = [], []
    for sen in senaryolar:
        pred = load_pred(sen, i)
        dice = df.loc[(df.senaryo == sen) & (df.id == i), "dice"].iloc[0]
        imgs += [img, pred, gt, error_map(pred, gt, fov, palette)]
        titles += [f"{sen}: Orijinal ({i})", f"{sen}: Tahmin", "Referans", f"Hata Haritası (Dice={dice:.3f})"]
    fig, _ = plot_panel(imgs, titles, ncols=4)
    hata_legend(fig, palette)
    save_fig(fig, "fig08_hata_haritasi" + ("_renk_koru" if palette == "renk_koru" else ""))


# ---------------- S5: ön işleme etkisi ----------------

DENEY_AD = {"kanal": "Kanal", "kontrast": "Kontrast", "blur": "Bulanıklaştırma"}
DEGER_AD = {"yesil": "Yeşil", "gri": "Gri", "kirmizi": "Kırmızı", "mavi": "Mavi",
            "clahe": "CLAHE", "histeq": "Hist. eşitleme", "yok": "Yok",
            "gaussian": "Gaussian", "median": "Median", "bilateral": "Bilateral"}


def s5_tablosu(kume="test"):
    """results.csv'den S5 deneylerini geniş tabloya çevirir: her satır bir (deney, değer),
    her taban için ortalama Dice, std ve tabana göre fark. Tabanın kendi değeri = taban senaryosu."""
    df = load_results()
    df = df[df.kume == kume]
    # Her deney için denenen değerler: tabanların kendi değerleri + S5 varyantları (sıra korunur)
    degerler = {}
    for taban in config.S5_TABANLAR:
        for deney in DENEY_AD:
            degerler.setdefault(deney, []).append(getattr(config, taban)[deney])
    for degisim in config.S5.values():
        for deney, deger in degisim.items():
            degerler[deney].append(deger)

    rows = []
    for deney, liste in degerler.items():
        for deger in sorted(set(liste), key=list(DEGER_AD).index):   # tekrarları at, sabit sırada göster
            row = {"Deney": DENEY_AD[deney], "Varyant": DEGER_AD[deger]}
            for taban in config.S5_TABANLAR:
                p0 = getattr(config, taban)
                sen = taban if p0[deney] == deger else f"S5_{taban}_{deney}_{deger}"
                d, d0 = df[df.senaryo == sen].dice, df[df.senaryo == taban].dice
                taban_mi = p0[deney] == deger
                row[f"{taban}_dice"] = d.mean() if len(d) else np.nan
                row[f"{taban}_std"] = d.std() if len(d) else np.nan
                row[f"{taban}_fark"] = d.mean() - d0.mean() if len(d) else np.nan
                row[f"{taban}_taban"] = taban_mi
            rows.append(row)
    return pd.DataFrame(rows)


def save_table_png(df, name, baslik):
    """Tabloyu PNG olarak kaydeder: başlık satırı koyu, satırlar değişmeli gri."""
    fig, ax = plt.subplots(figsize=(GENISLIK, 0.25 * (len(df) + 2)))
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.scale(1, 1.3)
    t.auto_set_column_width(list(range(df.shape[1])))   # sütun genişliği içeriğe göre, metin kesilmesin
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#d9d9d9")
        elif r % 2 == 0:
            cell.set_facecolor("#f2f2f2")
    ax.set_title(baslik, fontsize=8)
    save_fig(fig, name)


def tablo2_on_isleme(kume="test"):
    t = s5_tablosu(kume)
    out = t.drop(columns=[c for c in t if c.endswith("_taban")])
    out.round(4).to_csv(config.OUT_DIR / "tablo2_on_isleme_etkisi.csv", index=False, encoding="utf-8-sig")
    print("kaydedildi:", config.OUT_DIR / "tablo2_on_isleme_etkisi.csv")

    # Word için okunur biçim: "0.736 ± 0.048" ve işaretli fark; taban satırı "(taban)"
    goster = t[["Deney", "Varyant"]].copy()
    for taban in config.S5_TABANLAR:
        def hucre(r, tb=taban):
            if np.isnan(r[f"{tb}_dice"]):
                return "–"
            return f"{r[f'{tb}_dice']:.3f} ± {r[f'{tb}_std']:.3f}"
        def fark(r, tb=taban):
            if np.isnan(r[f"{tb}_dice"]):
                return "–"
            return "(taban)" if r[f"{tb}_taban"] else f"{r[f'{tb}_fark']:+.3f}"
        goster[f"{taban} tabanı Dice"] = t.apply(hucre, axis=1)
        goster[f"{taban} fark"] = t.apply(fark, axis=1)
    save_table_png(goster, "tablo2_on_isleme_etkisi", f"Tablo 2. Ön işleme etkisi ({kume} kümesi, ortalama Dice ± std)")


def fig14_on_isleme(kume="test"):
    """Her deney ayrı panel; her varyantta tabanlar yan yana çubuk. Değerler çubuk üstünde."""
    t = s5_tablosu(kume)
    deneyler = list(dict.fromkeys(t.Deney))
    genislikler = [len(t[t.Deney == d]) for d in deneyler]
    fig, axes = plt.subplots(1, len(deneyler), figsize=(GENISLIK, 2.8), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": genislikler})
    n = len(config.S5_TABANLAR)
    w = 0.8 / n
    for ax, deney in zip(axes, deneyler):
        sub = t[t.Deney == deney].reset_index(drop=True)
        x = np.arange(len(sub))
        for j, taban in enumerate(config.S5_TABANLAR):
            y, e = sub[f"{taban}_dice"], sub[f"{taban}_std"]
            xs = x + (j - (n - 1) / 2) * w
            ax.bar(xs, y, w * 0.92, yerr=e, color=config.SENARYO_RENK[taban], hatch=config.SENARYO_DESEN[taban],
                   edgecolor="white", linewidth=0, error_kw={"elinewidth": 0.6, "ecolor": "#555555", "capsize": 1.5},
                   label=f"{taban} tabanı")
            for xi, yi, ei, tb in zip(xs, y, e, sub[f"{taban}_taban"]):
                if not np.isnan(yi):
                    ax.text(xi, yi + ei + 0.015, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.5,
                            weight="bold" if tb else "normal", color="#222222")
        ax.set_xticks(x, sub.Varyant, rotation=30, ha="right")
        ax.set_title(deney)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(f"Ortalama Dice ({kume} kümesi)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=n, frameon=False)
    fig.supxlabel("Kalın değer = tabanın kendi ön işlemesi. Hata çubuğu = standart sapma.", fontsize=6.5, style="italic")
    save_fig(fig, "fig14_on_isleme_etkisi")


# ---------------- Yöntem karşılaştırması (S1-S4) ----------------

YONTEMLER = ["S1", "S2", "S3", "S4"]
METRIK_AD = {"dice": "Dice", "duyarlilik": "Duyarlılık", "ozgulluk": "Özgüllük",
             "dogruluk": "Doğruluk", "kesinlik": "Kesinlik"}
# Taslak yorumlar; grup rapora göre düzenleyebilir (sayılar test kümesinden)
YORUM = {
    "S1": "Global Otsu koyu arka planı (fovea, kenar) damar sanıyor; FP çok yüksek.",
    "S2": "Black-hat aydınlatmayı siliyor; hızlı ve dengeli. İnce kılcalları kaçırıyor.",
    "S3": "Kenar çifti kapamayla dolduruluyor; damarlar kalın, optik diskte FP.",
    "S4": "En yüksek Dice ve özgüllük; en yavaş. Optik disk kenarında yay biçimli FP.",
}


def yontem_df():
    df = load_results()
    return df[df.senaryo.isin(YONTEMLER) & df.dice.notna()]


def stil(ax):
    """Grafiklerde ortak sade eksen: üst/sağ çerçeve yok, açık yatay ızgara."""
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
    ax.set_axisbelow(True)
    for k in ["top", "right"]:
        ax.spines[k].set_visible(False)


def tablo1_yontemler(kume="test"):
    d = yontem_df()
    d = d[d.kume == kume]
    g = d.groupby("senaryo")
    ort, std = g[list(METRIK_AD)].mean(), g[list(METRIK_AD)].std()
    hiz = g.sure_sn.mean()

    csv = pd.DataFrame({"Yöntem": [config.SENARYO_AD[s] for s in YONTEMLER]})
    for m, ad in METRIK_AD.items():
        csv[ad] = ort.loc[YONTEMLER, m].round(4).values
        csv[ad + "_std"] = std.loc[YONTEMLER, m].round(4).values
    csv["Hız (sn/görüntü)"] = hiz.loc[YONTEMLER].round(4).values
    csv["Yorum"] = [YORUM[s] for s in YONTEMLER]
    csv.to_csv(config.OUT_DIR / "tablo1_yontem_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("kaydedildi:", config.OUT_DIR / "tablo1_yontem_karsilastirma.csv")

    # PNG: yorum sütunu Word'de ayrı yazılacağı için dar tabloda yok; en iyi değer kalın
    goster = pd.DataFrame({"Yöntem": csv["Yöntem"]})
    for m, ad in METRIK_AD.items():
        goster[ad] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(ort.loc[YONTEMLER, m], std.loc[YONTEMLER, m])]
    goster["Hız (sn)"] = [f"{v:.3f}" for v in hiz.loc[YONTEMLER]]
    save_table_png(goster, "tablo1_yontem_karsilastirma",
                   f"Tablo 1. Yöntem karşılaştırması ({kume} kümesi, ortalama ± std)")


def fig11_metrik_cubuk(kume="test"):
    """Gruplu çubuk: x = metrik, her grupta S1-S4. Hata çubuğu = std, değer üstte."""
    d = yontem_df()
    d = d[d.kume == kume]
    metrikler = ["dice", "duyarlilik", "ozgulluk"]
    x = np.arange(len(metrikler))
    w = 0.8 / len(YONTEMLER)
    fig, ax = plt.subplots(figsize=(GENISLIK, 2.8), layout="constrained")
    for j, s in enumerate(YONTEMLER):
        sub = d[d.senaryo == s]
        y, e = sub[metrikler].mean().values, sub[metrikler].std().values
        xs = x + (j - (len(YONTEMLER) - 1) / 2) * w
        ax.bar(xs, y, w * 0.92, yerr=e, color=config.SENARYO_RENK[s], hatch=config.SENARYO_DESEN[s],
               edgecolor="white", linewidth=0, label=config.SENARYO_AD[s],
               error_kw={"elinewidth": 0.6, "ecolor": "#555555", "capsize": 1.5})
        for xi, yi, ei in zip(xs, y, e):
            ax.text(xi, min(yi + ei, 1) + 0.015, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.5, color="#222222")
    ax.set_xticks(x, [METRIK_AD[m] for m in metrikler])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel(f"Ortalama ({kume} kümesi)")
    stil(ax)
    fig.legend(loc="outside upper center", ncol=len(YONTEMLER), frameon=False)
    save_fig(fig, "fig11_metrik_karsilastirma")


def fig12_dice_kutu():
    """Görüntü bazlı Dice dağılımı. Referansı olan tüm görüntüler (ayar + test) kullanılır."""
    d = yontem_df()
    fig, ax = plt.subplots(figsize=(GENISLIK, 2.8), layout="constrained")
    veri = [d[d.senaryo == s].dice.values for s in YONTEMLER]
    bp = ax.boxplot(veri, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": "#222222", "linewidth": 1})
    for kutu, s in zip(bp["boxes"], YONTEMLER):
        kutu.set(facecolor=config.SENARYO_RENK[s], hatch=config.SENARYO_DESEN[s], edgecolor="#444444",
                 linewidth=0.6, alpha=0.85)
    rng = np.random.default_rng(0)       # noktalar üst üste binmesin diye sabit tohumlu yatay kaydırma
    for i, s in enumerate(YONTEMLER, start=1):
        sub = d[d.senaryo == s]
        xs = i + rng.uniform(-0.12, 0.12, len(sub))
        ax.scatter(xs, sub.dice, s=9, color="#222222", edgecolor="white", linewidth=0.4, zorder=3)
        # En düşük Dice'lı görüntüyü kendi noktasının yanına yaz (aykırı adayı)
        k = int(np.argmin(sub.dice.values))
        ax.annotate(sub.id.values[k], (xs[k], sub.dice.values[k]), xytext=(4, 0), textcoords="offset points",
                    fontsize=6, va="center", color="#222222")
    ax.set_xticks(range(1, len(YONTEMLER) + 1), [config.SENARYO_AD[s] for s in YONTEMLER])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Dice")
    ax.set_title(f"Görüntü bazlı Dice dağılımı (n = {len(veri[0])}, ayar + test); etiket = en düşük görüntü")
    stil(ax)
    save_fig(fig, "fig12_dice_dagilimi")


def fig13_dice_isi_haritasi():
    """Satır: görüntü, sütun: yöntem. Tek tonlu (açık→koyu mavi) sıralı renk skalası."""
    from matplotlib.colors import LinearSegmentedColormap
    d = yontem_df()
    tablo = d.pivot(index="id", columns="senaryo", values="dice")[YONTEMLER].sort_index()
    kume = d.drop_duplicates("id").set_index("id").kume.loc[tablo.index]
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("mavi", ramp)

    fig, ax = plt.subplots(figsize=(GENISLIK * 0.62, 0.21 * len(tablo) + 0.9), layout="constrained")
    im = ax.imshow(tablo.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for r in range(tablo.shape[0]):
        satir = tablo.values[r]
        for c in range(tablo.shape[1]):
            v = satir[c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.55 else "#222222",
                    weight="bold" if v == satir.max() else "normal")   # satırın en iyi yöntemi kalın
    ax.set_xticks(range(len(YONTEMLER)), YONTEMLER)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(tablo)), [f"{i} ({k})" for i, k in zip(tablo.index, kume)])
    # ayar ve test kümeleri arasına ayırıcı çizgi
    sinir = (kume == "ayar").sum() - 0.5
    ax.axhline(sinir, color="white", linewidth=2)
    ax.tick_params(length=0)
    for k in ax.spines.values():
        k.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Dice")
    ax.set_xlabel("Kalın = o görüntüde en iyi yöntem", fontsize=6.5, style="italic")
    save_fig(fig, "fig13_dice_isi_haritasi")


if __name__ == "__main__":
    fig01_veri_seti()
    fig02_kanallar()
    fig08_hata_haritasi()
    fig08_hata_haritasi("renk_koru")
    fig14_on_isleme()
    tablo2_on_isleme()
    tablo1_yontemler()
    fig11_metrik_cubuk()
    fig12_dice_kutu()
    fig13_dice_isi_haritasi()
