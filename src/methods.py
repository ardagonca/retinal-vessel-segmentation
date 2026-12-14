"""Segmentasyon senaryoları. Her fonksiyon (maske 0/255, ara_adımlar sözlüğü) döndürür."""
import cv2
import numpy as np
from skimage.filters import frangi

import config
import preprocess as pp


def remove_small(mask, min_area):
    """Alanı min_area'dan küçük bağlı bileşenleri siler (izole gürültü lekeleri)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area   # 0 = arka plan
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def otsu_in_fov(gray, fov):
    """Otsu eşiğini SADECE FOV içindeki piksellerden hesaplar. Tüm görüntü kullanılsaydı
    siyah çerçeve histogramı ikiye bölerdi ve eşik damar yerine çerçeveyi ayırırdı."""
    t, _ = cv2.threshold(gray[fov > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.where((gray > t) & (fov > 0), 255, 0).astype(np.uint8), t


def s1_temel_hat(bgr, fov, p=config.S1):
    """S1: yeşil -> CLAHE -> Gaussian -> ters çevir -> Otsu -> açma/kapama -> küçük bileşen sil.
    Kanal/kontrast/blur seçimi config'den gelir; S5 bunları tek tek değiştirip etkisini ölçer."""
    green = pp.channel(bgr, p["kanal"])
    enh = pp.contrast(green, p["kontrast"], p["clahe_clip"], p["clahe_tile"])
    blur = pp.smooth(enh, p["blur"], p["blur_ksize"])
    inv = 255 - blur                     # damarlar koyu -> ters çevirince parlak "ön plan" olur
    th, t = otsu_in_fov(inv, fov)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["open_ksize"],) * 2)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close_ksize"],) * 2)
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, k_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)
    final = remove_small(closed, p["min_area"])

    steps = {"01_kanal": green, "02_kontrast": enh, "03_blur": blur, "04_ters": inv,
             "05_otsu": th, "06_acma": opened, "07_kapama": closed, "08_son": final}
    return final, steps


def s2_morfoloji(bgr, fov, p=config.S2):
    """S2: yeşil -> CLAHE -> black-hat -> Otsu/Adaptive -> küçük bileşen sil.
    Black-hat = kapama - görüntü: çekirdekten dar koyu yapıları (damarları) parlak çıkarır,
    yavaş değişen arka plan aydınlatmasını ise siler (S1'in global Otsu sorununun çözümü)."""
    green = pp.channel(bgr, p["kanal"])
    enh = pp.contrast(green, p["kontrast"], p["clahe_clip"], p["clahe_tile"])
    enh = pp.smooth(enh, p["blur"], p["blur_ksize"])   # varsayılan "yok"; sadece S5 deneylerinde kullanılır

    # FOV dışı siyah çerçeve black-hat'te "koyu yapı" sayılıp kenarda sahte halka üretmesin diye
    # dışarıyı FOV içinin medyanıyla dolduruyoruz.
    dolu = enh.copy()
    dolu[fov == 0] = int(np.median(enh[fov > 0]))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["bh_ksize"],) * 2)
    bh = cv2.morphologyEx(dolu, cv2.MORPH_BLACKHAT, k)

    if p["esik"] == "otsu":
        th, _ = otsu_in_fov(bh, fov)
    elif p["esik"] == "binary":
        # Sabit (global) eşik: tüm görüntüde aynı değer
        th = np.where((bh > p["binary_esik"]) & (fov > 0), 255, 0).astype(np.uint8)
    else:
        # Arka plan ~0 olduğu için eşik = yerel ortalama + adapt_c (C negatif verilir)
        yontem = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if p.get("adapt_yontem") == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
        th = cv2.adaptiveThreshold(bh, 255, yontem, cv2.THRESH_BINARY,
                                   p["adapt_block"], -p["adapt_c"])
        th[fov == 0] = 0
    # FOV kenarı vinyetleme yüzünden koyu bir şerit; black-hat onu damar sanıp halka çiziyor.
    # Kenardan fov_kenar piksel içeriyi atıyoruz (metrik yine tam FOV'da hesaplanır).
    k_fov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["fov_kenar"] + 1,) * 2)
    th[cv2.erode(fov, k_fov) == 0] = 0
    final = remove_small(th, p["min_area"])

    steps = {"01_kanal": green, "02_kontrast": enh, "03_blackhat": bh, "04_esik": th, "05_son": final}
    return final, steps


def s3_gradyan(bgr, fov, p=config.S3):
    """S3: yeşil -> CLAHE -> Gaussian -> Sobel büyüklüğü + Canny -> eşik -> birleştir -> kapama -> temizle.
    Gradyan damarın İÇİNİ değil KENARLARINI bulur (her damar için iki paralel çizgi);
    kapama bu iki kenarın arasını doldurarak damarı tek parça yapar."""
    green = pp.green_channel(bgr)
    enh = pp.clahe(green, p["clahe_clip"], p["clahe_tile"])
    dolu = enh.copy()
    dolu[fov == 0] = int(np.median(enh[fov > 0]))   # FOV sınırı en güçlü kenar olmasın
    blur = pp.gaussian(dolu, p["blur_ksize"])

    # Sobel: x ve y türevlerinin büyüklüğü sqrt(gx^2 + gy^2), FOV içine göre 0-255'e ölçeklenir
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    sobel = np.clip(mag / mag[fov > 0].max() * 255, 0, 255).astype(np.uint8)
    sobel_th, _ = otsu_in_fov(sobel, fov)

    canny = cv2.Canny(blur, p["canny_low"], p["canny_high"])

    birlesim = {"or": sobel_th | canny, "sobel": sobel_th, "canny": canny}[p["birlesim"]]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close_ksize"],) * 2)
    closed = cv2.morphologyEx(birlesim, cv2.MORPH_CLOSE, k)

    k_fov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["fov_kenar"] + 1,) * 2)
    closed[cv2.erode(fov, k_fov) == 0] = 0
    final = remove_small(closed, p["min_area"])

    steps = {"01_yesil": green, "02_clahe": enh, "03_gauss": blur, "04_sobel": sobel,
             "05_sobel_esik": sobel_th, "06_canny": canny, "07_birlesim": birlesim,
             "08_kapama": closed, "09_son": final}
    return final, steps


def s4_frangi(bgr, fov, p=config.S4):
    """S4: yeşil -> CLAHE -> Frangi -> normalize -> Otsu -> temizle.
    Frangi, Hessian özdeğerlerinden 'boru benzerliği' ölçer; sigma listesi farklı damar kalınlıklarını yakalar.
    black_ridges=True: koyu çizgisel yapıları (damarları) arar."""
    green = pp.green_channel(bgr)
    enh = pp.clahe(green, p["clahe_clip"], p["clahe_tile"])
    dolu = enh.copy()
    dolu[fov == 0] = int(np.median(enh[fov > 0]))   # FOV sınırı sahte çizgi yanıtı vermesin

    fr = frangi(dolu.astype(np.float32) / 255, sigmas=p["sigmas"], black_ridges=True)
    # Yanıt çok çarpık (birkaç dev değer); max yerine yüzdelikle ölçeklemek kontrastı korur
    ust = np.percentile(fr[fov > 0], p["norm_yuzdelik"])
    fr_n = np.clip(fr / ust * 255, 0, 255).astype(np.uint8)

    th, _ = otsu_in_fov(fr_n, fov)
    k_fov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["fov_kenar"] + 1,) * 2)
    th[cv2.erode(fov, k_fov) == 0] = 0
    final = remove_small(th, p["min_area"])

    steps = {"01_yesil": green, "02_clahe": enh, "03_frangi": fr_n, "04_otsu": th, "05_son": final}
    return final, steps


def s6_en_iyi(bgr, fov, p=config.S6):
    """S6: retina_kod'daki en iyi yapılandırma. yeşil -> CLAHE -> median -> Frangi -> yüzdelik kırpma
    -> Otsu x 0.6 -> FOV erozyonu -> açma/kapama -> küçük bileşen sil."""
    green = pp.green_channel(bgr)
    enh = pp.clahe(green, p["clahe_clip"], p["clahe_tile"])
    blur = cv2.medianBlur(enh, p["blur_ksize"])

    fr = frangi(blur.astype(np.float32) / 255, sigmas=p["sigmas"], black_ridges=True)
    fr = np.minimum(fr, np.percentile(fr[fov > 0], p["norm_yuzdelik"]))
    fr_n = np.clip(fr / max(fr[fov > 0].max(), 1e-12) * 255, 0, 255).astype(np.uint8)

    t, _ = cv2.threshold(fr_n[fov > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = np.where(fr_n > p["esik_carpan"] * t, 255, 0).astype(np.uint8)
    k_fov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["fov_kenar"] + 1,) * 2)
    th[cv2.erode(fov, k_fov) == 0] = 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["open_ksize"],) * 2)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close_ksize"],) * 2)
    temiz = cv2.morphologyEx(cv2.morphologyEx(th, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
    final = remove_small(temiz, p["min_area"])

    steps = {"01_yesil": green, "02_clahe": enh, "03_median": blur, "04_frangi": fr_n,
             "05_esik": th, "06_son": final}
    return final, steps


def s8_laplacian(bgr, fov, p=config.S8):
    """S8: yeşil -> CLAHE -> (FOV dışı doldur) -> Gaussian -> Laplacian |.| -> Otsu -> FOV erozyonu -> kapama -> temizle.
    Laplacian ikinci türevdir: ince koyu çizgide güçlü tepki verir ama gürültüye çok duyarlıdır."""
    green = pp.green_channel(bgr)
    enh = pp.clahe(green, p["clahe_clip"], p["clahe_tile"])
    dolu = enh.copy()
    dolu[fov == 0] = int(np.median(enh[fov > 0]))
    blur = pp.gaussian(dolu, p["blur_ksize"])

    lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=p["lap_ksize"])
    lap = np.clip(lap, 0, None)               # koyu çizgi = pozitif Laplacian
    lap_n = np.clip(lap / lap[fov > 0].max() * 255, 0, 255).astype(np.uint8)
    th, _ = otsu_in_fov(lap_n, fov)

    k_fov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p["fov_kenar"] + 1,) * 2)
    th[cv2.erode(fov, k_fov) == 0] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close_ksize"],) * 2)
    final = remove_small(cv2.morphologyEx(th, cv2.MORPH_CLOSE, k), p["min_area"])

    steps = {"01_yesil": green, "02_clahe": enh, "03_gauss": blur, "04_laplacian": lap_n,
             "05_esik": th, "06_son": final}
    return final, steps
