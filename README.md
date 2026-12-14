# Retinal Vessel Segmentation (DRIVE)

DRIVE retina görüntülerinde klasik görüntü işleme yöntemleriyle (CLAHE, Otsu, morfoloji, Frangi vb.) kan damarı segmentasyonu ve yöntem / ön işleme karşılaştırması.

## Kurulum
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
DRIVE veri setini (Kaggle sürümü) indirip `data/DRIVE/` altına koyun (`training/`, `test/`).

## Çalıştırma
```bash
cd src
python run_all.py              # tüm senaryolar, outputs/results.csv
python run_all.py --ornek 21   # tek görüntünün ara adımları
python visualize.py            # grafikler
```
Parametreler: `src/config.py`. Sonuç tabloları: `outputs/*.csv`.
