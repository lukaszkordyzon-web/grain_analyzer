"""Streamlit UI:  streamlit run app.py

Flow: 1. photos -> 2. scale + area (clicks) -> 3. how fine -> 4. analyse -> results.
"""
import dataclasses
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent / "src"))

from grain_analyzer import ui  # noqa: E402
from grain_analyzer.camera import DEFAULT_FOCAL_35MM, read_camera_meta  # noqa: E402
from grain_analyzer.export import grains_csv, summary_csv  # noqa: E402
from grain_analyzer.measure import SIZE_METRICS  # noqa: E402
from grain_analyzer.pipeline import (REFERENCES, DroneParams, measure_drone,  # noqa: E402
                                     plan_drone, preview_drone, segment_drone, working_side_for)
from grain_analyzer.scale import ARUCO_DICTS  # noqa: E402
from grain_analyzer.segmentation import SEGMENTER, make_segmenter  # noqa: E402
from grain_analyzer.stats import WEIGHTINGS, rr_x50  # noqa: E402
from grain_analyzer.viz import draw_overlay, plot_histogram, plot_psd  # noqa: E402

st.set_page_config(page_title="Analiza uziarnienia hałdy", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)
st.markdown(ui.topbar("Analiza uziarnienia hałdy ze zdjęć z drona", "Pomiar uziarnienia · FastSAM"),
            unsafe_allow_html=True)

KR_FIELDS = ("kr_D", "kr_B", "kr_S", "kr_H", "kr_W", "kr_Q", "kr_E", "kr_BCL", "kr_CCL", "kr_A")
TARGETS_CM = [10, 15, 20, 25, 30, 40, 50, 60, 80]


def version_info() -> dict:
    """What this deployment is actually running (branch, commit, key packages)."""
    import importlib.metadata as md
    import subprocess

    def pkg(name):
        try:
            return md.version(name)
        except Exception:
            return "brak"

    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=3,
                                  cwd=Path(__file__).parent).stdout.strip() or "?"
        except Exception:
            return "?"

    return {"gałąź (git)": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git("rev-parse", "--short", "HEAD"),
            "python": sys.version.split()[0], "ultralytics": pkg("ultralytics"),
            "torch": pkg("torch"), "streamlit": pkg("streamlit")}


@st.cache_resource(max_entries=1, show_spinner="Ładowanie modelu segmentacji…")
def get_segmenter():
    return make_segmenter()


class Stored:
    """An uploaded file kept in session state (UploadedFile widgets are dropped when not rendered)."""

    def __init__(self, name: str, size: int, data: bytes):
        self.name, self.size, self.data = name, size, data

    def getvalue(self) -> bytes:
        return self.data


def _fmt(v, floor):
    return f"< {floor:.0f}" if not np.isfinite(v) else f"{v:.0f}"


def kuzram_panel(est, res, fk):
    """Calibration of the Kuz-Ram model: correction factors ka (rock factor) and kn (uniformity index).
    Without a usable Rosin-Rammler fit only the model prediction is computed. Returns (out, out_low)."""
    import pandas as pd
    from grain_analyzer.blast import BlastInputs, calibrate

    store = st.session_state.setdefault("kr_store", {})
    for name in KR_FIELDS:                  # blast data is per photo: restore what was typed before
        if f"{name}_{fk}" not in st.session_state and f"{name}_{fk}" in store:
            st.session_state[f"{name}_{fk}"] = store[f"{name}_{fk}"]
    fit = est["fit"] if est else None
    x50_mm, n_meas = (rr_x50(fit), fit["n"]) if fit else (None, None)
    if est is None:
        st.warning(
            "Brak zmierzonego rozkładu Rosina–Rammlera, więc ka i kn nie da się policzyć. "
            + ("Wybierz w „Zaawansowane” ważenie **powierzchniowe (d²)** i uruchom analizę ponownie."
               if not res.bounds else
               "Dopasowanie do wiarygodnej części krzywej nie było wiarygodne (R² poniżej 0,9 albo za mało "
               "punktów). Spróbuj zmniejszyć „Najmniejszy kamień do zmierzenia”.")
            + " Możesz już teraz policzyć predykcję modelu z danych odpału.")
    st.caption("Wpisz dane odpału, którego dotyczy zdjęcie. Aplikacja policzy, co przewiduje model "
               "Kuz-Ram, i porówna z rozkładem Rosina–Rammlera zmierzonym ze zdjęcia: "
               "**ka = A zmierzone / A przyjęte**, **kn = n zmierzone / n z modelu**. "
               "Wzory są z literatury (Cunningham); zweryfikuj je z normą u siebie.")
    c1, c2, c3 = st.columns(3)
    D = c1.number_input("Średnica otworu D [mm]", 0.0, 500.0, 0.0, 1.0, key=f"kr_D_{fk}")
    B = c1.number_input("Nadkład B [m]", 0.0, 20.0, 0.0, 0.1, key=f"kr_B_{fk}")
    S = c1.number_input("Rozstaw S [m]", 0.0, 20.0, 0.0, 0.1, key=f"kr_S_{fk}")
    H = c2.number_input("Wysokość ławy H [m]", 0.0, 60.0, 0.0, 0.5, key=f"kr_H_{fk}")
    W = c2.number_input("Błąd wiercenia W (odch. std.) [m]", 0.0, 5.0, 0.0, 0.05, key=f"kr_W_{fk}")
    Q = c2.number_input("Ładunek na otwór Q [kg]", 0.0, 5000.0, 0.0, 1.0, key=f"kr_Q_{fk}")
    E = c3.number_input("Siła względna MW (ANFO = 100)", 1.0, 300.0, 100.0, 1.0, key=f"kr_E_{fk}")
    BCL = c3.number_input("Ładunek denny BCL [m]", 0.0, 60.0, 0.0, 0.1, key=f"kr_BCL_{fk}")
    CCL = c3.number_input("Ładunek kolumnowy CCL [m]", 0.0, 60.0, 0.0, 0.1, key=f"kr_CCL_{fk}")
    A = c3.number_input("Współczynnik skały A (przyjęty)", 0.0, 30.0, 0.0, 0.1, key=f"kr_A_{fk}",
                        help="Z opisu górotworu; 0 = nie podano (wtedy policzę tylko A zmierzone).")
    for name in KR_FIELDS:
        store[f"{name}_{fk}"] = st.session_state[f"{name}_{fk}"]
    inputs = BlastInputs(B, S, D, H, Q, E, W, BCL, CCL, A)
    out = calibrate(inputs, x50_mm, n_meas)
    # X50 below the measurement limit is an extrapolation: also show the extreme scenario
    # "everything unmeasured is fines" (smaller X50 -> smaller A)
    d50_low = est["D_low"]["D50"] if est else float("nan")
    out_low = calibrate(inputs, d50_low, None) if np.isfinite(d50_low) else None

    def f(v, fmt="{:.2f}"):
        return fmt.format(v) if v is not None else "—"

    rows = [("X50 zmierzone (dopasowanie Rosina–Rammlera) [cm]", f(x50_mm / 10 if x50_mm else None, "{:.1f}")),
            ("n zmierzone (dopasowanie)", f(n_meas)),
            ("Współczynnik ładowania K [kg/m³]", f(out["K"])),
            ("X50 z modelu [cm]", f(out["X50_model_cm"], "{:.1f}")),
            ("n z modelu", f(out["n_model"])),
            ("x_c z modelu (63,2% przechodzi) [cm]", f(out["xc_model_cm"], "{:.1f}")),
            ("A zmierzone (wsteczne) [–]", f(out["A_measured"])),
            ("A zmierzone — skrajnie (niezmierzone = sama drobnica) [–]",
             f(out_low["A_measured"]) if out_low else "—"),
            ("A przyjęte [–]", f(out["A_assumed"])),
            ("ka", f(out["ka"])),
            ("ka — skrajnie", f(out_low["ka"]) if out_low else "—"),
            ("kn", f(out["kn"]))]
    table = pd.DataFrame(rows, columns=["Wielkość", "Wartość"]).set_index("Wielkość")
    show_table(table)
    if out["ka"] is None and out["kn"] is None:
        st.info("Uzupełnij dane odpału (co najmniej D, B, S, H, Q oraz ładunki BCL/CCL dla kn; "
                "dla ka także współczynnik A).")
    if est and x50_mm < est["floor_mm"]:
        st.warning(f"X50 z dopasowania ({x50_mm:.0f} mm) leży poniżej zasięgu wiarygodnej ekstrapolacji "
                   f"({est['floor_mm']:.0f} mm): ka jest niepewne.")
    if out["ka"] is not None and 0 < A < 3:
        st.caption(f"ka zależy wprost od wpisanego A (tu {A:.1f}): wpisz współczynnik skały z opisu "
                   "górotworu, inaczej ka nie ma sensu. Samo A zmierzone nie zależy od tego pola.")
    if W == 0:
        st.caption("W = 0 oznacza idealne wiercenie. W praktyce błąd 0,1–0,3 m obniża n z modelu, "
                   "a więc podnosi kn.")
    st.caption("Uwaga: zdjęcie pokazuje powierzchnię hałdy, więc X50 bywa zawyżone, a n jest wrażliwe na "
               "zakres dopasowania i model segmentacji. Współczynniki z jednego odpału są orientacyjne; "
               "rzetelniejsza kalibracja wymaga kilkunastu odpałów w tych samych warunkach.")
    st.download_button("Pobierz kalibrację (CSV)", table.to_csv().encode("utf-8-sig"),
                       "kalibracja_kuzram.csv", "text/csv")
    return out, out_low


def show_table(df):
    """Mała tabela z jawną wysokością — automatyczna ucina ostatnie wiersze."""
    st.dataframe(df, width="content", height=(len(df) + 1) * 35 + 3)


def results_view(res, label, wt, bins, fk, cmp_names=None):
    """Tiles on top, the sub-analyses in tabs below. Tiles are filled last: they include the
    Kuz-Ram factors, which depend on the blast data typed in the Kuz-Ram tab."""
    import pandas as pd
    if res.grains.empty:
        st.warning("Nie wykryto ziaren — zmniejsz minimalny rozmiar lub zmień ustawienia.")
        return
    est = res.estimate
    heads = est["D"] if est else res.percentiles
    tiles_slot = st.empty()
    cmp_on = bool(cmp_names) and sum(k in cmp_names for k in st.session_state.get("results", {})) >= 2
    names_t = ["Przegląd", "Zdjęcie", "Krzywa uziarnienia", "Kuz-Ram", "Szczegóły", "Dane"]
    tabs = dict(zip(names_t + (["Porównanie"] if cmp_on else []),
                    st.tabs(names_t + (["Porównanie"] if cmp_on else []))))

    with tabs["Zdjęcie"]:
        c1, c2, c3 = st.columns([1, 1, 2])
        ids = c1.checkbox("Numery ziaren")
        by_size = c2.checkbox("Kolor wg rozmiaru", True,
                              help="Zielony = małe kamienie, czerwony = duże (skala logarytmiczna).")
        thick = c3.slider("Grubość konturu", 1, 8, 3)
        overlay = draw_overlay(res, ids, thick, by_size)
        st.image(overlay, width="stretch")
    with tabs["Krzywa uziarnienia"]:
        log_x = st.checkbox("Skala logarytmiczna osi X", True)
        fig = plot_psd(res, label, log_x)
        st.pyplot(fig)
        if res.bounds:
            with st.expander("Jak czytać krzywą"):
                st.markdown(
                    "To jedna krzywa dla całej powierzchni hałdy. **Niebieska** część to zmierzone kamienie; "
                    "na granicy pomiaru zaczyna się od udziału tego, czego nie zmierzono (traktowanego jako "
                    "drobnica). **Pomarańczowa** to jej szacowany ciąg dalszy poniżej granicy. Jasny pas to "
                    "niepewność: dolna linia oznacza, że niezmierzony obszar to w rzeczywistości szczeliny "
                    "i cień, a nie drobnica.")
        with st.expander("Histogram częstości (pomocniczy)"):
            st.pyplot(plot_histogram(res.sizes, res.percentiles, label, wt, bins))
    with tabs["Przegląd"]:
        p1, p2 = st.columns([1, 1.2])
        p1.image(overlay, width="stretch")
        p2.pyplot(fig)
        if res.notes:
            st.caption(f"⚠ {len(res.notes)} uwag do wyników: zakładka „Szczegóły”.")
    with tabs["Kuz-Ram"]:
        out, out_low = kuzram_panel(est, res, fk)
    with tabs["Szczegóły"]:
        if est:
            lo = est["D_low"]
            extreme = ", ".join(f"{k} ≥ {v:.0f} mm" for k, v in lo.items() if np.isfinite(v)
                                and abs(v - est["D"][k]) > 0.03 * v)
            st.markdown(
                "**D10/D50/D90 to szacunek dla całej powierzchni hałdy**, w tym drobnicy niewidocznej na "
                "zdjęciu: rozkład Rosina–Rammlera dopasowany do wiarygodnej części krzywej (kamienie ≥ "
                f"{est['reliable_mm'] / 10 if est['reliable_mm'] else res.min_size_mm / 10:.0f} cm; "
                f"R² = {est['fit']['r2']:.2f}) i przedłużony w dół."
                + (f" W skrajnym przypadku (całe niezmierzone to sama drobnica): {extreme}." if extreme else "")
                + f" Wartości poniżej {est['floor_mm']:.0f} mm nie są podawane (zbyt daleka ekstrapolacja).")
        if res.fractions:
            st.markdown("**Skład powierzchni według frakcji** (udział analizowanego obszaru)")
            show_table(pd.DataFrame({"Frakcja": [r["label"] for r in res.fractions],
                                     "Udział powierzchni": [f"{r['fraction']:.0%}" for r in res.fractions]}
                                    ).set_index("Frakcja"))
        if est:
            f = est["fit"]
            st.markdown("**Parametry rozkładu Rosina–Rammlera**")
            show_table(pd.DataFrame({
                "Parametr": ["x_c — rozmiar charakterystyczny (63,2% przechodzi) [mm]",
                             "n — wskaźnik jednorodności [–]",
                             "X50 = x_c·(ln 2)^(1/n) [mm]",
                             "R² dopasowania", "dopasowano do kamieni ≥ [cm]", "liczba punktów"],
                "Wartość": [f"{f['xc']:.0f}", f"{f['n']:.2f}", f"{rr_x50(f):.0f}", f"{f['r2']:.3f}",
                            f"{(est['reliable_mm'] or res.min_size_mm) / 10:.0f}", f"{f['n_points']}"]}
            ).set_index("Parametr"))
            st.caption("Parametry dotyczą **powierzchni** widocznej ze zdjęcia, więc X50 bywa zawyżone "
                       "(grubsze kamienie na wierzchu), a n jest wrażliwe na próg dopasowania.")
        if res.bounds:
            u = res.bounds["unmeasured_fraction"]
            st.markdown(
                f"**{u:.0%} powierzchni to materiał poniżej progu pomiaru (< {res.min_size_mm:.0f} mm), "
                "szczeliny, cień lub niewykryte kamienie.** Prawdziwe D leży między granicą dolną "
                "(tylko zmierzone kamienie) a górną (całe niezmierzone to drobnica).")
            d_lo, d_up = res.bounds["D_lower"], res.bounds["D_upper"]
            table = {"D": list(d_lo), "dolna granica [mm]": [f"{v:.0f}" for v in d_lo.values()],
                     "górna granica [mm]": [_fmt(d_up[k], res.min_size_mm) for k in d_lo]}
            if est:
                table["szacunek (Rosin–Rammler) [mm]"] = [_fmt(est["D"][k], est["floor_mm"]) for k in d_lo]
                table["skrajnie: sama drobnica [mm]"] = [_fmt(est["D_low"][k], est["floor_mm"]) for k in d_lo]
            show_table(pd.DataFrame(table).set_index("D"))
        for n in res.notes:
            st.warning(n)
    with tabs["Dane"]:
        st.dataframe(res.grains.round(3), width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Pobierz ziarna (CSV)", grains_csv(res), "ziarna.csv", "text/csv")
        d2.download_button("Pobierz podsumowanie (CSV)", summary_csv(res, label, wt),
                           "podsumowanie.csv", "text/csv")
    if cmp_on:
        with tabs["Porównanie"]:
            comparison_table(cmp_names)

    # ---- tiles (after the tabs: they need the Kuz-Ram result)
    def d_text(v):
        if not est:
            return f"{v:.1f}"
        return f"{v:.0f}" if np.isfinite(v) else f"< {est['floor_mm']:.0f}"

    def kv(v, fmt="{:.2f}"):
        return fmt.format(v) if v is not None else "—"

    chips = [ui.tile("Zmierzone kamienie", str(len(res.grains)), "", "ok")]
    for k, v in heads.items():
        chips.append(ui.tile(k + (" (szacunek)" if est else ""), d_text(v), "mm", "caution" if est else "ok"))
    if est:
        f = est["fit"]
        chips += [ui.tile("n (jednorodność)", f"{f['n']:.2f}", "", "caution"),
                  ui.tile("R² dopasowania", f"{f['r2']:.3f}", "", "ok" if f["r2"] >= 0.97 else "caution")]
    if res.bounds:
        u = res.bounds["unmeasured_fraction"]
        chips.append(ui.tile("Niezmierzone", f"{u:.0%}", "", "alert" if u > 0.5 else "caution",
                             "poniżej progu, szczeliny, cień"))
    chips.append(ui.tile("Skala (mediana)", f"{res.scale.mm_per_px:.3f}", "mm/px", "", res.scale.method))
    chips += [ui.tile("ka", kv(out["ka"]), "", "caution" if out["ka"] is not None else "",
                      "" if out["ka"] is not None else "dane odpału → Kuz-Ram"),
              ui.tile("kn", kv(out["kn"]), "", "caution" if out["kn"] is not None else "",
                      "" if out["kn"] is not None else "dane odpału → Kuz-Ram")]
    if out["A_measured"] is not None:
        chips.append(ui.tile("A zmierzone", kv(out["A_measured"]), "", "caution"))
    if out["X50_model_cm"] is not None:
        chips.append(ui.tile("X50 z modelu", kv(out["X50_model_cm"], "{:.1f}"), "cm"))
    if out["n_model"] is not None:
        chips.append(ui.tile("n z modelu", kv(out["n_model"])))
    tiles_slot.markdown(ui.tiles(chips), unsafe_allow_html=True)


def comparison_table(names: dict):
    """Side-by-side summary of all analysed photos (2+), with one CSV."""
    import pandas as pd
    done = [(names[k], v[0]) for k, v in st.session_state.get("results", {}).items() if k in names]
    if len(done) < 2:
        return
    rows = []
    for name, r in done:
        est = r.estimate
        D = est["D"] if est else {}
        fit = est["fit"] if est else None
        rows.append({
            "Zdjęcie": name,
            "D10 [mm]": D.get("D10", r.percentiles.get("D10")),
            "D50 [mm]": D.get("D50", r.percentiles.get("D50")),
            "D90 [mm]": D.get("D90", r.percentiles.get("D90")),
            "X50 RR [mm]": rr_x50(fit) if fit else None,
            "n RR": fit["n"] if fit else None,
            "R²": fit["r2"] if fit else None,
            "dopasowano od [cm]": (r.reliable_mm / 10) if (est and r.reliable_mm) else None,
            "kamieni": len(r.grains),
        })
    df = pd.DataFrame(rows).set_index("Zdjęcie")
    show_table(df.round(2).fillna("—"))
    fits = {round(x, 1) for x in df["dopasowano od [cm]"].dropna()}
    if len(fits) > 1:
        st.warning("Zdjęcia mają różne progi dopasowania Rosina–Rammlera, więc X50 i n nie są w pełni "
                   "porównywalne. Ustaw w „Zaawansowane” jeden próg (np. 25 cm) i przelicz je ponownie.")
    st.download_button("Pobierz porównanie (CSV)", df.round(3).to_csv().encode("utf-8-sig"),
                       "porownanie.csv", "text/csv")




# =========================================================================== flow
@dataclasses.dataclass
class Settings:
    target_cm: int
    tile: int
    min_d: int
    max_frac: float
    shadow_on: bool
    max_stone_m: float
    fit_cm: int
    metric: str
    weighting: str
    bins: int


def step_defs(ref):
    roi = [("roi0", "Obszar hałdy: lewy górny róg"), ("roi1", "Obszar hałdy: prawy dolny róg")]
    return {"person": [("head", "Czubek głowy człowieka"), ("feet", "Stopy człowieka")] + roi,
            "wall": [("head", "Górna krawędź ściany"),
                     ("feet", "Dolna krawędź ściany (pod górną, w tym samym pionie)")] + roi,
            "marker": roi}[ref]


def is_ready(ph):
    return all(k in ph["pts"] for k, _ in step_defs(ph["cfg"].get("ref", "person")))


def load_image(fk, upload):
    import io
    c = st.session_state.get("img_cache")
    if c and c[0] == fk:
        return c[1]
    img = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(upload.getvalue()))).convert("RGB"))
    st.session_state.img_cache = (fk, img)
    return img


def plan_photo(image, cfg, pts, S):
    """Everything derived from the clicks and settings: parameters, region, working resolution,
    tile count. None until the area is marked and the scale can be previewed."""
    H, W = image.shape[:2]
    base = DroneParams(
        reference=cfg["ref"], person_height_m=cfg["person_h"], wall_height_m=cfg["wall_h"],
        wall_slope_deg=cfg["wall_slope"], marker_size_mm=cfg["marker_mm"], marker_dict=cfg["marker_dict"],
        pitch_deg=cfg["pitch"], focal_35mm=cfg["focal"], tile=S.tile, min_diameter_px=S.min_d,
        max_area_frac=S.max_frac, size_metric=S.metric, weighting=S.weighting,
        shadow_ratio=0.6 if S.shadow_on else 0.0, max_stone_mm=S.max_stone_m * 1000,
        fit_from_mm=S.fit_cm * 10.0, max_tiles=max(DroneParams().max_tiles, SEGMENTER.max_tiles))
    if "roi0" not in pts or "roi1" not in pts:
        return None
    roi = (min(pts["roi0"][0], pts["roi1"][0]), min(pts["roi0"][1], pts["roi1"][1]),
           max(pts["roi0"][0], pts["roi1"][0]), max(pts["roi0"][1], pts["roi1"][1]))
    pv = preview_drone((H, W), base, pts.get("head"), pts.get("feet"), roi, image)
    if pv is None:
        return None
    long_side, s_orig = max(H, W), pv["mm_per_px_orig"]

    def plan_for(t_cm):
        need = working_side_for(t_cm * 10, s_orig, long_side, S.min_d)
        side = int(min(max(need, 1000), long_side))
        n, _ = plan_drone((H, W), roi, dataclasses.replace(base, max_side=side))
        return need, side, n

    need, side, n_t = plan_for(S.target_cm)
    return dict(base=base, roi=roi, s_orig=s_orig, long_side=long_side, need=need, max_side=side,
                n_t=n_t, plan_for=plan_for)


def app_key(fk, S, roi):
    # tied to what the user chose (photo, target size, area, tiling), NOT to the derived resolution
    # (that depends on the scale and would change with every tweak of the reference)
    return (fk, S.target_cm, S.tile, S.min_d, round(S.max_frac, 5), tuple(round(v) for v in roi))


def run_photo(fk, upload, S, bar=None, label=""):
    """Segment (or reuse the cached segmentation) and measure one photo; store the result."""
    ph = st.session_state.photos[fk]
    image = load_image(fk, upload)
    pl = plan_photo(image, ph["cfg"], ph["pts"], S)
    if pl is None:
        raise ValueError("Zaznacz wszystkie punkty na zdjęciu.")
    if pl["n_t"] > pl["base"].max_tiles:
        raise ValueError(f"Za dużo kafelków ({pl['n_t']}, limit {pl['base'].max_tiles}): wybierz większe "
                         "kamienie albo zaznacz mniejszy obszar.")
    key = app_key(fk, S, pl["roi"])
    cache = st.session_state.get("seg_cache")
    if cache and cache[0] == key:
        seg, max_side = cache[1], cache[2]
    else:
        st.session_state.pop("seg_cache", None)
        gc.collect()
        max_side = pl["max_side"]
        p = dataclasses.replace(pl["base"], max_side=max_side)
        seg = segment_drone(image, p, get_segmenter(), pl["roi"],
                            progress=(lambda f, t: bar.progress(f, label + t)) if bar else None,
                            model="fastsam")
        st.session_state.seg_cache = (key, seg, max_side)
        st.session_state.sec_per_tile = seg.seconds / max(seg.n_tiles, 1)
    p = dataclasses.replace(pl["base"], max_side=max_side)
    res = measure_drone(seg, p, ph["pts"].get("head"), ph["pts"].get("feet"))
    st.session_state.setdefault("results", {})[fk] = (res, (SIZE_METRICS[S.metric], S.weighting, S.bins))


with st.sidebar:
    from grain_analyzer.device import describe_device
    st.caption(f"Obliczenia: {describe_device()}")
    with st.expander("Informacje o wersji"):
        st.json(version_info())

# ------------------------------------------------------------------ state kept across steps
# Streamlit forgets the state of widgets that are not rendered in a run. Only one step is shown at a
# time, so everything the user entered lives in plain dicts: uploaded files (files_store), per-photo
# points/settings (photos), global settings (gset), results (results).
STEP_LABELS = ["Zdjęcia", "Skala i obszar", "Dokładność", "Analiza i wyniki"]
GDEF = dict(target_cm=25, tile=SEGMENTER.tile, min_d=12, max_frac_pct=2.0, shadow_on=True,
            max_stone_m=3.0, fit_cm=0, metric="ecd", weighting="area", bins=20)
gset = st.session_state.setdefault("gset", dict(GDEF))
for _k, _v in GDEF.items():
    gset.setdefault(_k, _v)
store = st.session_state.setdefault("files_store", {})
photos = st.session_state.setdefault("photos", {})
results = st.session_state.setdefault("results", {})
st.session_state.setdefault("step_nav", STEP_LABELS[0])


def make_S() -> Settings:
    g = st.session_state.gset
    return Settings(g["target_cm"], g["tile"], g["min_d"], g["max_frac_pct"] / 100, g["shadow_on"],
                    g["max_stone_m"], int(g["fit_cm"]), g["metric"], g["weighting"], g["bins"])


def gw(fn, name, label, **kw):
    """Global setting widget whose value survives the step being hidden."""
    k = f"g_{name}"
    if k not in st.session_state:
        st.session_state[k] = st.session_state.gset[name]
    st.session_state.gset[name] = fn(label, key=k, **kw)
    return st.session_state.gset[name]


def go(i: int):
    st.session_state.step_nav = STEP_LABELS[i]


def nav_buttons(i: int, can_next: bool = True, hint: str = ""):
    c1, c2, c3 = st.columns([1, 1, 4])
    if i > 0:
        c1.button("← Wstecz", key=f"back_{i}", on_click=go, args=(i - 1,))
    if i < len(STEP_LABELS) - 1:
        c2.button("Dalej →", key=f"next_{i}", type="primary", on_click=go, args=(i + 1,),
                  disabled=not can_next)
        if not can_next and hint:
            c3.caption(hint)


# ------------------------------------------------------------------ step rail (real navigation)
cur_fk = st.session_state.get("active_fk")
step_now = STEP_LABELS.index(st.session_state.step_nav)
done = [bool(store),
        cur_fk in photos and is_ready(photos[cur_fk]),
        bool(st.session_state.get("visited3")),
        cur_fk in results]
st.markdown("<style>" + "".join(
    f'.st-key-nav [data-testid="stRadioGroup"]>div:nth-child({i + 1})>label>div::before'
    '{border-color:var(--good)!important;}' for i, d in enumerate(done) if d and i != step_now) + "</style>",
    unsafe_allow_html=True)
with st.container(key="nav"):
    st.radio("Krok", STEP_LABELS, key="step_nav", horizontal=True, label_visibility="collapsed")
step = STEP_LABELS.index(st.session_state.step_nav)

# ------------------------------------------------------------------ 1. photos
if step == 0:
    with st.container(key="sec1"):
        st.header("1. Zdjęcia")
        gen = st.session_state.setdefault("upload_gen", 0)
        new = st.file_uploader("Dodaj zdjęcia z drona (oryginały z metadanymi; może być kilka)",
                               type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
                               accept_multiple_files=True, key=f"upload_{gen}")
        if new:                                    # move into our own store, then reset the uploader
            for u in new:
                store.setdefault(f"{u.name}|{u.size}", Stored(u.name, u.size, u.getvalue()))
            st.session_state.upload_gen = gen + 1
            st.rerun()
        if store:
            st.markdown("**Wgrane zdjęcia**")
            for k, u in list(store.items()):
                r1, r2 = st.columns([6, 1])
                r1.markdown(f"{'✅' if k in results else ('🟢' if k in photos and is_ready(photos[k]) else '⚪')}"
                            f" {u.name} · {u.size / 1e6:.1f} MB")
                if r2.button("Usuń", key=f"del_{k}"):
                    for d in (store, photos, results):
                        d.pop(k, None)
                    st.rerun()
            st.caption("✅ przeanalizowane · 🟢 punkty zaznaczone · ⚪ jeszcze nie zaznaczone")
        with st.expander("Jak to działa", expanded=not store):
            st.markdown(
                "1. **Wgraj** jedno lub kilka zdjęć hałdy.\n"
                "2. **Skala i obszar**: kliknij człowieka (głowa i stopy) albo ścianę o znanej wysokości "
                "(góra i dół), potem dwa rogi obszaru hałdy.\n"
                "3. **Dokładność**: wybierz, jak drobne kamienie mierzyć.\n"
                "4. **Analiza i wyniki**: krzywa uziarnienia, D10/D50/D90, kontury i kalibracja Kuz-Ram. "
                "Dla kilku zdjęć powstaje tabela porównawcza.")
        nav_buttons(0, bool(store), "Najpierw wgraj zdjęcie.")
    st.stop()

if not store:
    st.info("Najpierw wgraj zdjęcie (krok 1).")
    st.stop()

files = store
names = {k: u.name for k, u in files.items()}
for k, u in files.items():
    if k not in photos:
        m = read_camera_meta(u.getvalue())
        photos[k] = {"pts": {}, "meta": m, "cfg": dict(
            ref=st.session_state.get("last_ref", "person"), person_h=1.75, wall_h=10.0, wall_slope=90.0,
            marker_mm=200.0, marker_dict="4x4_50",
            pitch=abs(m.gimbal_pitch_deg) if m.gimbal_pitch_deg is not None else 45.0,
            focal=float(m.focal_35mm or DEFAULT_FOCAL_35MM))}


def status(k):
    return "✅" if k in results else ("🟢" if is_ready(photos[k]) else "⚪")


keys_all = list(files)
fk = st.session_state.get("active_fk")
if fk not in files:
    fk = keys_all[0]
if len(files) > 1:
    st.caption("  ·  ".join(f"{status(k)} {names[k]}" for k in files)
               + "   (✅ przeanalizowane · 🟢 gotowe do analizy · ⚪ brak punktów)")
    fk = st.radio("Które zdjęcie ustawiasz?", keys_all, index=keys_all.index(fk), horizontal=True,
                  format_func=lambda k: names[k])
st.session_state.active_fk = fk
ph, upload = photos[fk], files[fk]
cfg, pts = ph["cfg"], ph["pts"]
image = load_image(fk, upload)
H, W = image.shape[:2]
meta = ph["meta"]


def cw(fn, name, label, default, **kw):
    """Per-photo widget: its value survives switching to another photo (stored in cfg)."""
    k = f"{name}_{fk}"
    if k not in st.session_state:
        st.session_state[k] = cfg.get(name, default)
    cfg[name] = fn(label, key=k, **kw)
    return cfg[name]


# ------------------------------------------------------------------ 2. scale + area
if step == 1:
    with st.container(key="sec2"):
        st.header("2. Skala i obszar hałdy")
        ref = cw(st.radio, "ref", "Skąd wziąć skalę?", "person",
                 options=list(REFERENCES), format_func=REFERENCES.get, horizontal=True,
                 help="Zaznaczasz na zdjęciu coś o znanym rozmiarze. Człowiek i ściana wymagają kliknięcia "
                      "dwóch punktów; znacznik jest wykrywany sam.")
        st.session_state.last_ref = ref
        if cfg.get("ref_prev") not in (None, ref):                    # another reference: its own points
            pts.pop("head", None)
            pts.pop("feet", None)
            st.session_state.pop(f"step_{fk}", None)
        cfg["ref_prev"] = ref

        c1, c2 = st.columns(2)
        if ref == "person":
            with c1:
                cw(st.number_input, "person_h", "Wzrost człowieka w kadrze [m]", 1.75, min_value=1.2,
                   max_value=2.2, step=0.05)
        elif ref == "wall":
            with c1:
                cw(st.number_input, "wall_h", "Wysokość ściany [m]", 10.0, min_value=1.0, max_value=100.0, step=0.5)
            with c2:
                slopes = {"Pionowa": 90.0, "Lekko pochylona (ok. 80°)": 80.0, "Mocno pochylona (ok. 70°)": 70.0}
                sel = cw(st.selectbox, "slope_name", "Nachylenie ściany", "Pionowa", options=list(slopes),
                         help="Ściana pochylona od kamery daje inną skalę niż pionowa.")
                cfg["wall_slope"] = slopes[sel]
        else:
            with c1:
                cw(st.number_input, "marker_mm", "Bok znacznika ArUco [mm]", 200.0, min_value=20.0,
                   max_value=5000.0)
            with c2:
                cw(st.selectbox, "marker_dict", "Słownik ArUco", "4x4_50", options=list(ARUCO_DICTS))

        pitch0 = abs(meta.gimbal_pitch_deg) if meta.gimbal_pitch_deg is not None else 45.0
        focal0 = float(meta.focal_35mm or DEFAULT_FOCAL_35MM)
        cam_ok = meta.gimbal_pitch_deg is not None and meta.focal_35mm is not None
        with st.expander("Kamera: kąt i ogniskowa " + ("(wczytane z metadanych ✓)" if cam_ok
                                                       else "(⚠ brak w metadanych, sprawdź)"), expanded=not cam_ok):
            cc1, cc2 = st.columns(2)
            with cc1:
                cw(st.number_input, "pitch", "Kąt kamery w dół [°] (90 = prosto w dół)", float(pitch0),
                   min_value=5.0, max_value=90.0, step=1.0,
                   help="Z metadanych DJI (GimbalPitchDegree); jeśli ich brak, wpisz z aplikacji DJI Pilot.")
            with cc2:
                cw(st.number_input, "focal", "Ogniskowa ekw. 35 mm [mm]", focal0, min_value=8.0, max_value=200.0,
                   step=1.0)

        from streamlit_image_coordinates import streamlit_image_coordinates  # noqa: E402

        STEPS = [(k, f"{i + 1}. {lab}") for i, (k, lab) in enumerate(step_defs(ref))]
        keys = [k for k, _ in STEPS]
        first_missing = next((i for i, k in enumerate(keys) if k not in pts), len(keys) - 1)
        if f"step_{fk}" not in st.session_state:
            st.session_state[f"step_{fk}"] = first_missing
        if f"_next_{fk}" in st.session_state:                          # auto-advance after a click
            st.session_state[f"step_{fk}"] = min(st.session_state.pop(f"_next_{fk}"), len(STEPS) - 1)
        if st.session_state[f"step_{fk}"] >= len(STEPS):
            st.session_state[f"step_{fk}"] = 0
        n_done = sum(k in pts for k in keys)
        if n_done < len(keys):
            st.info(f"**Zaznaczone {n_done} z {len(keys)}. Teraz kliknij na zdjęciu: "
                    f"{STEPS[first_missing][1][3:]}**")
        else:
            st.success("Wszystkie punkty zaznaczone. Aby poprawić punkt, wybierz go poniżej i kliknij nowe miejsce.")

        def undo_point():
            for i in range(len(keys) - 1, -1, -1):
                if keys[i] in pts:
                    pts.pop(keys[i])
                    st.session_state[f"step_{fk}"] = i
                    return

        def clear_points():
            pts.clear()
            st.session_state[f"step_{fk}"] = 0

        pt_step = st.radio("Który punkt ustawiasz?", range(len(STEPS)), horizontal=True,
                           format_func=lambda i: STEPS[i][1], key=f"step_{fk}")
        b1, b2, _ = st.columns([1, 1, 2])
        b1.button("↩ Cofnij punkt", on_click=undo_point, disabled=not pts)
        b2.button("🗑 Wyczyść punkty", on_click=clear_points, disabled=not pts)

        DW = min(1000, W)
        sc = DW / W
        prev = cv2.resize(image, (DW, round(H * sc)), interpolation=cv2.INTER_AREA)
        for key, col in (("head", (255, 0, 255)), ("feet", (255, 0, 255)),
                         ("roi0", (255, 160, 0)), ("roi1", (255, 160, 0))):
            if key in pts:
                cv2.circle(prev, (int(pts[key][0] * sc), int(pts[key][1] * sc)), 6, col, 2)
        if "head" in pts and "feet" in pts:
            cv2.line(prev, tuple(int(v * sc) for v in pts["head"]),
                     tuple(int(v * sc) for v in pts["feet"]), (255, 0, 255), 2)
        if "roi0" in pts and "roi1" in pts:
            cv2.rectangle(prev, tuple(int(v * sc) for v in pts["roi0"]),
                          tuple(int(v * sc) for v in pts["roi1"]), (255, 160, 0), 2)

        # one click widget and one "last click" per photo: otherwise the previous photo's last click
        # comes back as a "new" click after switching and moves a point
        click = streamlit_image_coordinates(Image.fromarray(prev), key=f"img_click_{fk}", width=DW)
        last_clicks = st.session_state.setdefault("last_click_by", {})
        if click and (click["x"], click["y"]) != last_clicks.get(fk):
            last_clicks[fk] = (click["x"], click["y"])
            pts[STEPS[pt_step][0]] = (click["x"] / sc, click["y"] / sc)
            if pt_step < len(STEPS) - 1:
                st.session_state[f"_next_{fk}"] = pt_step + 1
            st.rerun()
        st.caption({
            "person": "Człowiek jest tylko linijką skali: kliknij dokładnie czubek głowy i stopy. ",
            "wall": "Kliknij górną i dolną krawędź ściany jedną pionową linią; dół musi leżeć na "
                    "tym samym terenie co hałda. ",
            "marker": "Znacznik zostanie znaleziony automatycznie. ",
        }[ref] + f"Obszar hałdy zawęża analizę do kamieni (bez ścian, kałuż i podłoża). Zdjęcie: {W}×{H} px.")
        nav_buttons(1, is_ready(ph), "Zaznacz wszystkie punkty, aby przejść dalej.")
    st.stop()

def plan_caption(pl, S, show: bool):
    """Estimate shown under the settings; returns whether the analysis can run."""
    if pl is None:
        if show:
            st.caption("Zaznacz wszystkie punkty (krok 2), aby zobaczyć, jak drobne kamienie da się zmierzyć.")
        return False
    cache = st.session_state.get("seg_cache")
    cached = bool(cache and cache[0] == app_key(fk, S, pl["roi"]))
    max_side, n_t, base = (cache[2] if cached else pl["max_side"]), pl["n_t"], pl["base"]
    if cached:
        n_t, _ = plan_drone((H, W), pl["roi"], dataclasses.replace(base, max_side=max_side))
    if pl["need"] > pl["long_side"] and show:
        st.warning(f"To zdjęcie ma za małą rozdzielczość, by mierzyć kamienie od {S.target_cm} cm (przy pełnej "
                   f"rozdzielczości najmniejszy mierzony kamień to ok. {S.min_d * pl['s_orig'] / 10:.0f} cm). "
                   "Użyję pełnej rozdzielczości.")
    achieved_cm = S.min_d * pl["s_orig"] * pl["long_side"] / max_side / 10
    sec = st.session_state.get("sec_per_tile")
    msg = (f"Najmniejszy mierzony kamień ≈ **{achieved_cm:.0f} cm** · rozdzielczość robocza {max_side} px · "
           f"kafelków: **{n_t}** (limit {base.max_tiles})"
           + (f" · ok. {n_t * sec / 60:.1f} min" if sec and not cached else "") + ".")
    if cached:
        msg += " Segmentacja jest już policzona: zmiana skali i statystyk jest natychmiastowa."
    if n_t > base.max_tiles:
        fits = next((t for t in TARGETS_CM if pl["plan_for"](t)[2] <= base.max_tiles), None)
        if show:
            st.warning(msg + " To za dużo dla tego serwera. "
                       + (f"Wybierz kamienie od ≥ {fits} cm" if fits else "Zaznacz mniejszy obszar hałdy") + ".")
        return False
    if show:
        st.caption(msg)
    return True


# ------------------------------------------------------------------ 3. how fine
S = make_S()
if step == 2:
    with st.container(key="sec3"):
        st.session_state.visited3 = True
        st.header("3. Jak drobne kamienie mierzyć?")
        gw(st.select_slider, "target_cm", "Najmniejszy kamień do zmierzenia [cm]", options=TARGETS_CM,
           help="Aplikacja sama dobiera rozdzielczość. Drobniejsze kamienie = więcej obliczeń i zdjęcie "
                "o odpowiednio wysokiej rozdzielczości.")
        with st.expander("Zaawansowane"):
            gw(st.slider, "tile", "Rozmiar kafelka [px]", min_value=480, max_value=1280, step=32,
               help="Mniejszy kafelek = więcej kafelków (dłużej), ale drobniejsze kamienie "
                    "i mniej pamięci. Domyślnie 640 px.")
            gw(st.slider, "min_d", "Min. średnica kamienia [px]", min_value=6, max_value=60,
               help="Mniejsze obiekty nie są liczone (nierozróżnialne).")
            gw(st.slider, "max_frac_pct", "Maks. pole kamienia [% obszaru]", min_value=0.2, max_value=10.0)
            gw(st.checkbox, "shadow_on", "Odrzucaj cienie (ciemne, jednolite plamy)",
               help="Rzucany cień obok głazu bywa obrysowany jak kamień. "
                    "Ciemny kamień w zacienionym miejscu zostaje.")
            gw(st.number_input, "max_stone_m", "Maks. rozmiar kamienia [m]", min_value=0.5, max_value=20.0, step=0.5,
               help="Większe „kamienie” to zwykle maski cienia lub ściany.")
            gw(st.number_input, "fit_cm", "Próg dopasowania Rosina–Rammlera [cm] (0 = automatycznie)",
               min_value=0, max_value=200, step=5,
               help="Rozkład Rosina–Rammlera jest dopasowywany tylko do kamieni większych niż "
                    "ten próg. Ustaw ten sam próg (np. 25 cm) dla wszystkich zdjęć, aby "
                    "wyniki były porównywalne.")
            gw(st.selectbox, "metric", "Miara wielkości", options=list(SIZE_METRICS), format_func=SIZE_METRICS.get)
            gw(st.radio, "weighting", "Ważenie krzywej i D10/D50/D90", options=list(WEIGHTINGS),
               format_func=WEIGHTINGS.get,
               help="Dla zdjęć z góry standardem jest udział powierzchni. Drobnica (frakcje, "
                    "szacunek, granice) jest liczona tylko dla tego ważenia.")
            gw(st.slider, "bins", "Liczba przedziałów histogramu pomocniczego", min_value=5, max_value=60)
        S = make_S()
        plan_caption(plan_photo(image, cfg, pts, S), S, True)
        nav_buttons(2, True)
    st.stop()

pl = plan_photo(image, cfg, pts, S)
can_run = plan_caption(pl, S, False)


# ------------------------------------------------------------------ 4. analyse + results
with st.container(key="sec4"):
    st.header("4. Analiza i wyniki")
    ready = [k for k in files if is_ready(photos[k])]
    a1, a2, a3 = st.columns([2, 3, 5])
    go_one = a1.button("▶ Analizuj to zdjęcie", type="primary", disabled=not can_run)
    go_all = a2.button(f"▶▶ Analizuj wszystkie gotowe ({len(ready)})",
                       disabled=len(ready) < 2) if len(files) > 1 else False
    with a3:
        if pl is not None:
            plan_caption(pl, S, True)
        else:
            st.caption("Przycisk odblokuje się, gdy zaznaczysz wszystkie punkty (krok 2).")

    todo = [fk] if go_one else (ready if go_all else [])
    errors = []
    if todo:
        bar = st.progress(0.0, "Start…")
        try:
            for i, k in enumerate(todo):
                label = f"Zdjęcie {i + 1}/{len(todo)}: " if len(todo) > 1 else ""
                try:
                    run_photo(k, files[k], S, bar, label)
                except ValueError as e:
                    errors.append(f"{names[k]}: {e}")
        finally:
            bar.empty()
    for e in errors:
        st.error(e)

    # -------------------------------------------------------------- results
    if fk in results:
        res, (label, wt, bins_) = results[fk]
        st.caption("Wyniki dla: **" + names[fk] + "**")
        results_view(res, label, wt, bins_, fk, names)
    else:
        comparison_table(names)
    nav_buttons(3)
