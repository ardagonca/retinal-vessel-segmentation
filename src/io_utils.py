"""Görüntü/maske okuma-yazma ve DRIVE örneklerini listeleme."""
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import config


def read_image(path):
    """Renkli görüntüyü BGR okur. cv2.imread Türkçe karakterli yollarda bozulduğu için
    dosyayı önce byte olarak okuyup imdecode ile çözüyoruz."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {path}")
    return img


def read_mask(path):
    """Maskeyi (gif/tif/png) Pillow ile okur, 0/255 ikili uint8 döndürür.
    OpenCV gif okuyamadığı için Pillow kullanıyoruz."""
    m = np.array(Image.open(path).convert("L"))
    return np.where(m > 127, 255, 0).astype(np.uint8)


def write_image(path, img):
    """PNG yazar (yine Türkçe yol sorunu yüzünden imencode + tofile)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Yazılamadı: {path}")
    buf.tofile(str(path))


def _by_id(folder):
    """Klasördeki dosyaları baştaki numaraya göre eşler: '21_training.tif' -> '21'."""
    if not folder.is_dir():
        return {}
    return {p.name.split("_")[0]: p for p in folder.iterdir() if p.is_file()}


def list_samples(split):
    """split: 'ayar', 'test' veya 'gorsel'. Her örnek için {'id','image','manual','fov'} yolları döner.
    Referans maske yoksa 'manual' None olur ve uyarı verilir."""
    base = config.DATA_DIR / config.SPLITS[split]
    images = _by_id(base / config.IMG_DIR)
    if split in config.SPLIT_IDS:   # aynı klasörü paylaşan kümeleri numaraya göre ayır
        images = {i: p for i, p in images.items() if i in config.SPLIT_IDS[split]}
    if not images:
        raise FileNotFoundError(f"Görüntü bulunamadı: {base / config.IMG_DIR} (config.DATA_DIR'i kontrol et)")
    manuals, fovs = _by_id(base / config.MANUAL_DIR), _by_id(base / config.FOV_DIR)

    eksik = [i for i in images if i not in manuals]
    if eksik:
        warnings.warn(f"'{split}' kümesinde {len(eksik)} görüntünün referans maskesi yok; "
                      f"bunlar için metrik hesaplanamaz.")
    return [{"id": i, "image": images[i], "manual": manuals.get(i), "fov": fovs.get(i)}
            for i in sorted(images)]
