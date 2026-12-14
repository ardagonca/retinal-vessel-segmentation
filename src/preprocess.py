"""Ön işleme adımları: kanal seçimi, kontrast iyileştirme, bulanıklaştırma."""
import cv2


def green_channel(bgr):
    """Fundus görüntüsünde damar/arka plan kontrastı en yüksek kanal yeşildir
    (kırmızı doygun, mavi gürültülü). OpenCV sırası BGR olduğu için indeks 1."""
    return bgr[:, :, 1]


def channel(bgr, ad):
    """ad: 'yesil', 'kirmizi', 'mavi' veya 'gri' (üç kanalın ağırlıklı ortalaması)."""
    if ad == "gri":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr[:, :, {"mavi": 0, "yesil": 1, "kirmizi": 2}[ad]]


def clahe(gray, clip=2.0, tile=8):
    """Bölgesel histogram eşitleme. Global eşitlemeden farkı: aydınlatma görüntü
    boyunca değiştiği için her karoda ayrı eşitler, clip ile gürültü patlamasını sınırlar."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def contrast(gray, ad, clip=2.0, tile=8):
    """ad: 'clahe', 'histeq' (global histogram eşitleme) veya 'yok'."""
    if ad == "clahe":
        return clahe(gray, clip, tile)
    if ad == "histeq":
        return cv2.equalizeHist(gray)
    return gray


def gaussian(gray, ksize=5):
    """Yüksek frekanslı gürültüyü bastırır; eşiklemede tuz-biber noktalarını azaltır."""
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def smooth(gray, ad, ksize=5):
    """ad: 'yok', 'gaussian', 'median' (tuz-biber gürültüsüne dayanıklı) veya
    'bilateral' (kenarları koruyarak düzleştirir; sigma değerleri OpenCV örneklerindeki gibi 75)."""
    if ad == "yok":
        return gray
    if ad == "gaussian":
        return gaussian(gray, ksize)
    if ad == "median":
        return cv2.medianBlur(gray, ksize)
    return cv2.bilateralFilter(gray, ksize, 75, 75)
