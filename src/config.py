"""Proje genelindeki yollar ve parametreler. Parametre ayarı sadece buradan yapılır."""
from pathlib import Path

# --- Yollar ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "DRIVE"          # Kaggle'dan inen DRIVE klasörü buraya
OUT_DIR = ROOT / "outputs"
MASK_OUT = OUT_DIR / "masks"
FIG_OUT = OUT_DIR / "figures"
RESULTS_CSV = OUT_DIR / "results.csv"

# Kaggle DRIVE sürümünde test/ klasörünün referans maskesi YOK. Bu yüzden referanslı 20 eğitim
# görüntüsünü ikiye bölüyoruz: 21-30 parametre ayarı, 31-40 nihai test (ayar sırasında hiç bakılmaz).
# "gorsel" = resmi test klasörü; metrik hesaplanamaz, sadece görsel örnek olarak kullanılır.
SPLITS = {"ayar": "training", "test": "training", "gorsel": "test"}
SPLIT_IDS = {"ayar": [str(i) for i in range(21, 31)], "test": [str(i) for i in range(31, 41)]}
IMG_DIR, MANUAL_DIR, FOV_DIR = "images", "1st_manual", "mask"

# --- S1: Temel hat parametreleri ---
S1 = {
    "kanal": "yesil",      # "yesil", "gri", "kirmizi", "mavi"
    "kontrast": "clahe",   # "clahe", "histeq", "yok"
    "blur": "gaussian",    # "gaussian", "median", "bilateral"
    "clahe_clip": 2.0,    # CLAHE kontrast sınırı
    "clahe_tile": 8,       # CLAHE karo sayısı (8x8)
    "blur_ksize": 5,       # Gaussian çekirdek boyutu (tek sayı)
    "open_ksize": 3,       # açma: tek piksellik gürültüyü siler
    "close_ksize": 3,      # kapama: damardaki küçük kopuklukları kapatır
    "min_area": 50,        # bundan küçük bağlı bileşenler gürültü sayılır
}

# --- S5: Ön işleme etkisi ---
# Taban hat sabit; her varyant tabandan SADECE bir ön işleme seçimini değiştirir. Referans = tabanın kendisi.
# S1 zayıf (Dice ~0.3) olduğu için farklar güçlü bir yöntemde de görülsün diye S2 de taban olarak kullanılır.
S5_TABANLAR = ["S1", "S2"]
S5 = {
    "kontrast_yok":   {"kontrast": "yok"},
    "blur_gaussian":  {"blur": "gaussian"},     # S1'de tabanla aynı olduğu için atlanır
    "kontrast_histeq": {"kontrast": "histeq"},
    "blur_median":    {"blur": "median"},
    "blur_bilateral": {"blur": "bilateral"},
    "kanal_gri":      {"kanal": "gri"},
    "kanal_kirmizi":  {"kanal": "kirmizi"},
    "kanal_mavi":     {"kanal": "mavi"},
}

# --- S2: Morfoloji (black-hat) parametreleri ---
S2 = {
    "kanal": "yesil",
    "kontrast": "clahe",
    "blur": "yok",         # S2'de bulanıklaştırma yok; S5 deneyleri için seçilebilir
    "blur_ksize": 5,
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "bh_ksize": 15,        # eliptik çekirdek; en kalın damardan geniş olmalı (11-17 denendi)
    "esik": "adaptive",    # "otsu" veya "adaptive" (ayar kümesinde adaptive daha iyi: 0.665 vs 0.574)
    "adapt_block": 25,     # adaptive: komşuluk boyutu (tek sayı)
    "adapt_c": 8,          # adaptive: yerel ortalamanın bu kadar üstü damar sayılır
    "fov_kenar": 3,        # FOV kenarındaki sahte halkayı silmek için içeri daraltma (piksel)
    "min_area": 50,
}

# --- S3: Gradyan (Sobel + Canny) parametreleri ---
S3 = {
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "blur_ksize": 5,
    "canny_low": 40,       # Canny histerezis alt eşiği
    "canny_high": 100,     # Canny histerezis üst eşiği
    "birlesim": "canny",   # "or" (Sobel | Canny), "sobel" veya "canny"; ayar kümesi: canny 0.656, or 0.644, sobel 0.513
    "close_ksize": 7,      # damarın iki kenarı arasını dolduracak kadar büyük olmalı
    "fov_kenar": 8,        # FOV sınırındaki gradyanı atmak için içeri daraltma (piksel)
    "min_area": 50,
}

# --- S4: Frangi parametreleri ---
S4 = {
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "sigmas": (2, 3, 4),   # Gaussian ölçekleri ≈ damar yarıçapları; ayar: (2,3,4) 0.715, (1,2,3) 0.678
    "norm_yuzdelik": 90,   # yanıt bu yüzdeliğe göre 0-255 ölçeklenir; 100 (=max) Dice 0.01, 90 en iyi
    "fov_kenar": 5,
    "min_area": 50,
}

# --- S6: retina_kod'daki en iyi yapılandırma (median + Frangi + Otsu x0.6 + FOV erozyonu) ---
# Not: bu değerler retina_kod'da 480'lik taramayla seçildi (ayar = ilk 10, doğrulama = 31-40). Bu projedeki
# ayar/test bölünmesiyle aynı görüntüler olduğundan, S6 diğer senaryolarla adil karşılaştırılabilir.
S6 = {
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "blur_ksize": 5,       # median
    "sigmas": (1, 2, 3),
    "norm_yuzdelik": 90,
    "esik_carpan": 0.6,    # Otsu eşiğinin 0.6 katı: daha duyarlı, daha çok damar
    "fov_kenar": 4,        # 9x9 elips ile erozyon (= 2*4+1)
    "open_ksize": 3,
    "close_ksize": 3,
    "min_area": 60,
}

# --- S7: Eşik türü deneyi (S2'nin black-hat haritası üzerinde, sadece eşikleme değişir) ---
S7_ESIK = {
    "otsu":           {"esik": "otsu"},
    "binary":         {"esik": "binary", "binary_esik": 12},
    "adaptive_mean":  {"esik": "adaptive", "adapt_yontem": "mean"},
    "adaptive_gauss": {"esik": "adaptive", "adapt_yontem": "gaussian"},
}

# --- S8: Laplacian ile damar vurgulama ---
S8 = {
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "blur_ksize": 5,
    "lap_ksize": 3,
    "close_ksize": 3,
    "fov_kenar": 8,
    "min_area": 50,
}

# --- Görselleştirme ---
VIS_ORNEKLER = ["21", "34"]     # fig01'de iki satır; ilki diğer şekillerde ana örnek
HATA_PALETI = "standart"        # "standart" veya "renk_koru"
HATA_RENKLERI = {               # RGB
    "standart":  {"TP": (0, 200, 0),     "FP": (230, 0, 0),    "FN": (0, 90, 255)},
    "renk_koru": {"TP": (255, 255, 255), "FP": (255, 140, 0),  "FN": (0, 220, 255)},
}
# Senaryo renkleri sabit: her şekilde S1..S4 aynı renk. Renk körlüğü testi geçti (en kötü komşu ΔE 11.8);
# turuncu/camgöbeği/sarı beyaz zeminde 3:1'in altında, o yüzden çubuklara değer yazılır ve tablo eşlik eder.
SENARYO_RENK = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S6": "#8e44ad", "S8": "#7f8c8d"}
# Gri tonlu baskıda renkler karışmasın diye her senaryonun sabit bir tarama deseni de var
SENARYO_DESEN = {"S1": "////", "S2": "", "S3": "....", "S4": "xxxx", "S6": "\\\\", "S8": "++"}
SENARYO_AD = {"S1": "S1 Temel hat (Otsu)", "S2": "S2 Black-hat", "S3": "S3 Gradyan (Canny)", "S4": "S4 Frangi", "S6": "S6 Median+Frangi (retina_kod)", "S8": "S8 Laplacian"}
