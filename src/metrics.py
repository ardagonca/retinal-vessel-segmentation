"""Segmentasyon metrikleri. Tüm sayımlar SADECE FOV (görüş alanı) içindeki piksellerde yapılır;
dışarıdaki siyah çerçeve sayılsaydı TN şişer ve doğruluk/özgüllük yapay olarak yüksek çıkardı."""
import numpy as np


def evaluate(pred, ref, fov):
    """pred, ref, fov: 0/255 (veya bool) maskeler. Metrik sözlüğü döndürür."""
    pred, ref, fov = pred > 0, ref > 0, fov > 0
    p, r = pred[fov], ref[fov]

    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))
    tn = int(np.sum(~p & ~r))

    def div(a, b):
        return a / b if b else 0.0

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "dogruluk": div(tp + tn, tp + fp + fn + tn),
        "duyarlilik": div(tp, tp + fn),       # damarların ne kadarını bulduk
        "ozgulluk": div(tn, tn + fp),         # arka planı ne kadar doğru bıraktık
        "kesinlik": div(tp, tp + fp),
        "dice": div(2 * tp, 2 * tp + fp + fn),  # F1 ile aynı
        "iou": div(tp, tp + fp + fn),
    }


if __name__ == "__main__":
    # Öz-kontrol: referansı kendisiyle karşılaştırınca Dice = 1 olmalı.
    rng = np.random.default_rng(0)
    ref = (rng.random((50, 50)) > 0.8).astype(np.uint8) * 255
    fov = np.zeros_like(ref); fov[5:45, 5:45] = 255
    assert evaluate(ref, ref, fov)["dice"] == 1.0

    # Elle hesaplanabilen küçük örnek: 4 piksellik FOV.
    pred = np.array([[255, 255], [0, 0]]); ref2 = np.array([[255, 0], [255, 0]]); fov2 = np.full((2, 2), 255)
    m = evaluate(pred, ref2, fov2)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (1, 1, 1, 1)
    assert m["dice"] == 0.5 and abs(m["iou"] - 1 / 3) < 1e-9

    # FOV dışındaki hata sayılmamalı.
    pred3 = ref.copy(); pred3[0, 0] = 255 - pred3[0, 0]
    assert evaluate(pred3, ref, fov)["dice"] == 1.0
    print("metrics.py öz-kontrol: OK")
