"""Tüm görüntüler x tüm senaryolar. Kullanım:
    python run_all.py                     -> her iki kümede çalıştır, results.csv yaz
    python run_all.py --ornek 21          -> tek görüntünün ara adımlarını outputs/figures'a kaydet
"""
import argparse
import time
from functools import partial

import pandas as pd

import config
import io_utils as io
import methods
from metrics import evaluate

SENARYOLAR = {"S1": methods.s1_temel_hat, "S2": methods.s2_morfoloji, "S3": methods.s3_gradyan, "S4": methods.s4_frangi, "S6": methods.s6_en_iyi, "S8": methods.s8_laplacian}
# S5: tabanların ön işleme varyantları -> 'S5_S1_kanal_gri' gibi ayrı senaryolar olarak çalışır.
# Tabanla aynı olan varyant (ör. S1 + gaussian) atlanır; onun sonucu tabanın kendisidir.
for taban in config.S5_TABANLAR:
    p0 = getattr(config, taban)
    for ad, degisim in config.S5.items():
        if any(p0[k] != v for k, v in degisim.items()):
            SENARYOLAR[f"S5_{taban}_{ad}"] = partial(SENARYOLAR[taban], p={**p0, **degisim})   # yeni senaryolar buraya eklenecek

# S7: eşik türü deneyi -> 'S7_binary', 'S7_adaptive_mean' ... (S2'nin black-hat haritası, sadece eşik değişir)
for ad, degisim in config.S7_ESIK.items():
    SENARYOLAR[f"S7_{ad}"] = partial(methods.s2_morfoloji, p={**config.S2, **degisim})


def run_one(sample, name, fn):
    """Tek görüntüde bir senaryoyu çalıştırır; maske, ara adımlar, metrikler ve süre döner."""
    bgr = io.read_image(sample["image"])
    fov = io.read_mask(sample["fov"])
    t0 = time.perf_counter()
    mask, steps = fn(bgr, fov)
    sure = time.perf_counter() - t0
    m = evaluate(mask, io.read_mask(sample["manual"]), fov) if sample["manual"] else {}
    return bgr, mask, steps, m, sure


def ornek_kaydet(img_id, kume):
    sample = next((s for s in io.list_samples(kume) if s["id"] == img_id), None)
    if sample is None:
        raise SystemExit(f"'{kume}' kümesinde {img_id} numaralı görüntü yok.")
    for name, fn in SENARYOLAR.items():
        bgr, mask, steps, m, sure = run_one(sample, name, fn)
        out = config.FIG_OUT / f"{name}_{img_id}"
        io.write_image(out / "00_orijinal.png", bgr)
        for k, v in steps.items():
            io.write_image(out / f"{k}.png", v)
        if sample["manual"]:
            io.write_image(out / "99_referans.png", io.read_mask(sample["manual"]))
        print(f"{name} [{img_id}] {sure:.2f} sn -> {out}")
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})


def hepsi():
    rows = []
    for kume in config.SPLITS:
        for s in io.list_samples(kume):
            for name, fn in SENARYOLAR.items():
                _, mask, _, m, sure = run_one(s, name, fn)
                io.write_image(config.MASK_OUT / name / f"{s['id']}.png", mask)
                rows.append({"kume": kume, "id": s["id"], "senaryo": name, "sure_sn": sure, **m})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_CSV, index=False)
    ozet = df.groupby(["kume", "senaryo"])[["dice", "duyarlilik", "ozgulluk", "dogruluk", "sure_sn"]].agg(["mean", "std"])
    print(ozet.round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ornek", help="görüntü numarası, ör. 21")
    ap.add_argument("--kume", default="ayar", choices=list(config.SPLITS))
    a = ap.parse_args()
    ornek_kaydet(a.ornek, a.kume) if a.ornek else hepsi()
