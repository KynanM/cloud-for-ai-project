"""Het bewijs achter elke keuze: vergelijkingen, foutenanalyse en gevoeligheid.

python -m src.research.experiments

Alles gebruikt dezelfde split, dezelfde nachten (zie `evaluation.min_coverage`), dezelfde
capaciteit en dezelfde beslisregel als src.evaluate. Keuzes vallen op de validatie. De test
komt alleen voor in de modelvergelijking en de tabellen die als "alleen rapporteren" gemerkt
zijn, met wat al vastlag.

Schrijft naar `<results>/audit/`:

model_comparison.csv  alle modellen, per boeking en per hotel-nacht, met reken- en
                       voorspeltijd (R7)
night_diagnosis.csv      per hotel-nacht van het gekozen model: verwacht, echt, k, euro (R8)
loss.csv            waar de euro's blijven liggen: het maximum, voorzichtigheid of
                       doorverwijzen, per model en hotel (R8)
segment_night.csv      fout en verlies per hotel en maand (R8)
segment_booking.csv    voorspeld tegenover echt per segment van boekingen (R8)
split.csv              willekeurige split tegenover de split in de tijd (AUC)
experiments.csv       gerichte varianten tegenover de referentie, op de validatie (R9)
threshold.csv            de zekerheid, met k = 0 als nulbeleid, op de validatie (R10)
dispersion.csv          geen, de huidige en een herijkte spreidingscorrectie (G4)
robustness.csv        het vaste beleid (zekerheid 0,80) bij andere r en w (R11)
scenario_optimum.csv   welke zekerheid bij welke r en w past (R11)
maximum.csv            een maximum per nacht (5, 7,5, 10 % of geen) als beleidskeuze (R11)
without_brake.csv         de modellen met het maximum van deel 1 (5 %) en zonder, met en zonder
                       spreidingsfactor: wat kost elke rem?
coverage_effect.csv     de MAE met alle nachten en met alleen de volledige (dekkingsregel)
retraining.csv        vast model tegenover elke maand hertrainen, met het embargo (B1)
retraining_month.csv  dezelfde vergelijking per hotel en maand: verdwijnt de seizoensbias?
"""

import copy
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from ..config import load_config
from ..data import arrival_date, load_data, prepare, stop_on_error
from ..evaluate import VARIANTS, confidences_profit_curve, name, with_variant
from ..logbook import set_up_logging
from ..nights import (
    assess,
    capacity,
    coverage,
    dispersion_factor,
    occupancy,
    only_complete,
    per_night,
)
from ..probabilities import predict_probabilities
from ..train import build_pipeline, features_and_label, limits, splits

logger = logging.getLogger(__spec__.name if __name__ == "__main__" else __name__)

CHOSEN = ("boosting", False)
RG = [("validation", "training", "validation"), ("test", "retraining", "test")]


class Setup:
    """Wat elke vergelijking deelt: de data, de split, de capaciteit en de bezetting."""

    def __init__(self, raw: pd.DataFrame, cfg: dict, test_toegestaan: bool = False):
        """`test_toegestaan`: alleen voor wat als "alleen rapporteren" gemerkt is. Een experiment
        dat kiest, mag de test niet zien: ze is al niet meer blind (rapport/rapport.md, §5)."""
        self.test_toegestaan = test_toegestaan
        self.cfg = cfg
        self.df = prepare(raw, cfg)
        self.parts = splits(self.df, cfg)
        self.g = limits(cfg)
        self.occupied = occupancy(raw)
        self.cap = capacity(
            self.occupied, self.g["training_end"], cfg["advice"]["capacity_percentile"]
        )
        self._coverage = {
            period: coverage(self.df, self.g[f"{period}_start"], self.g[f"{period}_end"])
            for period in ["validation", "test"]
        }

    def run(
        self, c: dict, period: str, learn: str, measure: str, window_months: int | None = None
    ) -> dict:
        """Leer, voorspel en tel per hotel-nacht. Geeft kansen, label, nachten en tijden.

        Met `window_months` leert het model alleen van de laatste maanden vóór het einde
        van de training.
        """
        if measure == "test" and not self.test_toegestaan:
            raise PermissionError(
                "De test is afgeschermd: geef test_toegestaan=True, en alleen voor rapporteren"
            )
        train_part = self.parts[learn]
        if window_months is not None:
            arrival = arrival_date(train_part)
            train_part = train_part[arrival > arrival.max() - pd.DateOffset(months=window_months)]
        X, y = features_and_label(train_part, c)
        start = time.perf_counter()
        model = build_pipeline(c).fit(X, y)
        fit_time = time.perf_counter() - start
        ym = self.parts[measure][c["target"]]
        start = time.perf_counter()
        p = predict_probabilities(model, self.parts[measure], c)
        predict_time = time.perf_counter() - start
        nights = only_complete(
            per_night(
                self.parts[measure], p, c, self.g[f"{period}_start"], self.g[f"{period}_end"]
            ),
            self._coverage[period],
            c["evaluation"]["min_coverage"],
        )
        return {
            "train_auc": roc_auc_score(y, predict_probabilities(model, train_part, c)),
            "p": p,
            "y": ym.to_numpy(),
            "nights": nights,
            "fit_time_s": fit_time,
            "predict_time_ms_per_1000": 1000 * predict_time / len(ym) * 1000,
        }


def booking_diagnostics(y: np.ndarray, p: np.ndarray) -> dict:
    """Diagnostiek per boeking (geen ML-metriek van deel 1): AUC, Brier, log-loss en gemiddelden."""
    return {
        "auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "mean_probability": p.mean(),
        "basiskans": y.mean(),
    }


def both(table: pd.DataFrame) -> pd.Series:
    """De rij "beide" (beide hotels samen) uit een beoordeling per hotel."""
    return table[table["hotel"] == "both"].iloc[0]


# ---------------------------------------------------------------------------------- R7


def model_comparison(o: Setup) -> tuple[pd.DataFrame, dict]:
    """Alle varianten, met dezelfde data, dezelfde nachten en dezelfde beslisregel."""
    rows, saved = [], {}
    for kind, country in VARIANTS:
        c = with_variant(o.cfg, kind, country)
        for period, learn, measure in RG:
            r = o.run(c, period, learn, measure)
            if period == "validation":
                factor = dispersion_factor(r["nights"])
            table = assess(r["nights"], factor, o.cap, o.occupied, c)
            for _, row in table.iterrows():
                rows.append(
                    {
                        "period": period,
                        "model": name(kind, country),
                        **row.to_dict(),
                        "factor": factor.get(row["hotel"], np.nan),
                        **booking_diagnostics(r["y"], r["p"]),
                        "fit_time_s": r["fit_time_s"],
                        "predict_time_ms_per_1000": r["predict_time_ms_per_1000"],
                    }
                )
            saved[(kind, country, period)] = {**r, "factor": factor, "cfg": c}
    return pd.DataFrame(rows), saved


# ---------------------------------------------------------------------------------- R8


def losses(n: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per volgeboekte nacht: wat met perfecte kennis te halen was, en waar het verschil zit.

    perfect        r × adr × echt: elke kamer die vrijkomt, extra verkocht, zonder maximum
    through_maximum   r × adr × (echt − maximum): ook met perfecte kennis niet toegelaten
    through_caution r × adr × (min(echt, maximum) − k): toegelaten, maar niet geadviseerd
    through_walked  w × adr × (k − echt): te veel geadviseerd
    De som van euro en de drie verliezen is perfect.
    """
    r, w = cfg["amounts"]["r"], cfg["amounts"]["w"]
    full = n[n["full"]].copy()
    full["perfect"] = r * full["adr"] * full["actual"]
    full["through_maximum"] = r * full["adr"] * np.maximum(full["actual"] - full["maximum"], 0)
    full["through_caution"] = (
        r * full["adr"] * np.maximum(np.minimum(full["actual"], full["maximum"]) - full["k"], 0)
    )
    full["through_walked"] = w * full["adr"] * np.maximum(full["k"] - full["actual"], 0)
    return full


def loss_table(saved: dict, o: Setup) -> pd.DataFrame:
    """Waar de euro's verloren gaan tegenover perfect advies: door het maximum, door voorzicht
    (te weinig kamers) of door doorverwezen gasten, per volle nacht."""
    rows = []
    for kind, country in VARIANTS:
        if country:
            continue
        for period, _, _ in RG:
            b = saved[(kind, country, period)]
            _, n = assess(b["nights"], b["factor"], o.cap, o.occupied, b["cfg"], detail=True)
            full = losses(n, b["cfg"])
            for hotel, group in [*full.groupby("hotel"), ("both", full)]:
                totals = group[
                    ["perfect", "euro", "through_maximum", "through_caution", "through_walked"]
                ]
                rows.append(
                    {
                        "period": period,
                        "model": name(kind, country),
                        "hotel": hotel,
                        "full_nights": len(group),
                        **(totals.sum() / max(len(group), 1)).to_dict(),
                    }
                )
    out = pd.DataFrame(rows)
    out["share_met"] = out["euro"] / out["perfect"]
    return out


def night_diagnosis(saved: dict, o: Setup) -> pd.DataFrame:
    """Elke hotel-nacht van het gekozen model, met advies, uitkomst en euro's: voor de analyses."""
    rows = []
    for period, _, _ in RG:
        b = saved[(*CHOSEN, period)]
        _, n = assess(b["nights"], b["factor"], o.cap, o.occupied, b["cfg"], detail=True)
        n["factor"] = n["hotel"].map(b["factor"])
        rows.append(n.assign(period=period))
    columns = [
        "period", "hotel", "night", "bookings", "expected", "actual", "variance", "factor",
        "maximum", "k", "adr", "occupied", "full", "euro", "walked",
    ]  # fmt: skip
    return pd.concat(rows, ignore_index=True)[columns]


def segment_night(diag: pd.DataFrame, o: Setup) -> pd.DataFrame:
    """Per periode, hotel en maand: fout, adviezen en verlies. Elke nacht telt één keer."""
    v = losses(diag, o.cfg)
    diag = diag.assign(month=diag["night"].dt.to_period("M").astype(str))
    v = v.assign(month=v["night"].dt.to_period("M").astype(str))
    rows = []
    for (period, hotel, month), group in diag.groupby(["period", "hotel", "month"]):
        full = v[(v["period"] == period) & (v["hotel"] == hotel) & (v["month"] == month)]
        rows.append(
            {
                "period": period,
                "hotel": hotel,
                "month": month,
                "nights": len(group),
                "mae": (group["expected"] - group["actual"]).abs().mean(),
                "bias": (group["expected"] - group["actual"]).mean(),
                "mean_actual": group["actual"].mean(),
                "mean_k": group["k"].mean(),
                "zero_advice": (group["k"] == 0).mean(),
                "max_advice": (group["k"] == group["maximum"]).mean(),
                "full_nights": len(full),
                "euro": full["euro"].sum(),
                "through_maximum": full["through_maximum"].sum(),
                "through_caution": full["through_caution"].sum(),
                "through_walked": full["through_walked"].sum(),
            }
        )
    return pd.DataFrame(rows)


def segments(part: pd.DataFrame) -> dict[str, pd.Series]:
    """De groepen waarin de fout per boeking bekeken wordt: hotel, segment, lead time, enz."""
    nights = part["stays_in_weekend_nights"] + part["stays_in_week_nights"]
    return {
        "hotel": part["hotel"],
        "market_segment": part["market_segment"],
        "lead_time": pd.cut(
            part["lead_time"],
            [0, 60, 120, 240, np.inf],
            right=False,
            labels=["<60", "60-120", "120-240", "240+"],
        ).astype(str),
        "stay": pd.cut(nights, [0, 1, 3, 7, np.inf], labels=["1", "2-3", "4-7", "8+"]).astype(str),
        "agent": np.where(part["agent"].isna(), "geen agent", "via agent"),
        "customer_type": part["customer_type"],
        "deposit_type": part["deposit_type"],
        "month": part["arrival_date_month"],
    }


def segment_booking(saved: dict, o: Setup) -> pd.DataFrame:
    """Voorspeld tegenover echt per segment, per boeking. Voor de oorzaak van de fout, niet
    voor de euro's: die tellen per nacht, anders tel je dezelfde euro meermaals."""
    rows = []
    for kind, country in [("rule_of_thumb", False), CHOSEN]:
        for period, _, measure in RG:
            b = saved[(kind, country, period)]
            part = o.parts[measure]
            for dimension, value in segments(part).items():
                table = pd.DataFrame({"value": np.asarray(value), "p": b["p"], "y": b["y"]})
                for w, group in table.groupby("value"):
                    rows.append(
                        {
                            "period": period,
                            "model": name(kind, country),
                            "dimension": dimension,
                            "value": w,
                            "bookings": len(group),
                            "predicted": group["p"].sum(),
                            "actual": int(group["y"].sum()),
                            "predicted_actual": group["p"].sum() / max(group["y"].sum(), 1),
                            "difference": group["p"].sum() - group["y"].sum(),
                        }
                    )
    return pd.DataFrame(rows)


def random_split(o: Setup) -> pd.DataFrame:
    """Waarom de split in de tijd: dezelfde modellen met een willekeurige split.

    Willekeurig: 80/20 over training en validatie samen (de test blijft erbuiten). In de tijd:
    leren op de training, meten op de validatie. Het verschil in AUC is de toekomst die bij een
    willekeurige split in de training lekt.
    """
    from sklearn.model_selection import train_test_split

    together = pd.concat([o.parts["training"], o.parts["validation"]])
    learn, measure = train_test_split(together, test_size=0.2, random_state=o.cfg["model"]["seed"])
    rows = []
    for kind in ["logreg", "boosting"]:
        c = with_variant(o.cfg, kind, False)
        for split, a, b in [
            ("random", learn, measure),
            ("in de tijd", o.parts["training"], o.parts["validation"]),
        ]:
            model = build_pipeline(c).fit(*features_and_label(a, c))
            rows.append(
                {
                    "model": kind,
                    "split": split,
                    "auc": roc_auc_score(b[c["target"]], predict_probabilities(model, b, c)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- R9


def variant(cfg: dict, **change) -> dict:
    """Een kopie van de config met wijzigingen; `a__b=w` zet cfg["a"]["b"] op w."""
    c = copy.deepcopy(cfg)
    for path, value in change.items():
        target = c
        keys = path.split("__")
        for s in keys[:-1]:
            target = target[s]
        target[keys[-1]] = value
    return c


def window_trials(o: Setup, basis: dict) -> list[tuple[str, str, dict]]:
    """Hoeveel historiek: het model op 12 maanden, de vuistregel met en zonder venster."""
    rule_of_thumb = with_variant(o.cfg, "rule_of_thumb", False)
    return [
        ("training_window", "boosting, alleen de laatste 12 maanden", {**basis, "_window": 12}),
        (
            "baseline-window",
            "vuistregel, venster 12 maanden",
            variant(rule_of_thumb, rule_of_thumb__window_months=12),
        ),
        (
            "baseline-window",
            "vuistregel, alle historiek",
            variant(rule_of_thumb, rule_of_thumb__window_months=None),
        ),
    ]


def feature_trials(basis: dict) -> list[tuple[str, str, dict]]:
    """Eén feature erbij (het weeknummer) of eraf (`adr`)."""
    num = basis["features"]["numeric"]
    return [
        (
            "feature: weeknummer",
            "boosting + arrival_date_week_number",
            variant(basis, features__numeric=[*num, "arrival_date_week_number"]),
        ),
        (
            "feature: adr",
            "boosting zonder adr",
            variant(basis, features__numeric=[k for k in num if k != "adr"]),
        ),
    ]


def model_trials(basis: dict) -> list[tuple[str, str, dict]]:
    """Regularisatie en weging van boosting.

    Eén ronde regularisatie, gestart omdat de AUC op de training (0,85) ver boven die op de
    validatie lag (0,69), verder dan bij de vuistregel (0,65 tegenover 0,56). De eerste instelling
    had 200 iteraties; 100 iteraties was aantoonbaar beter en is overgenomen. Geen tweede ronde:
    anders wordt het een zoektocht op de validatie.
    """
    boosting = basis["model"]["boosting"]
    small = {**boosting, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 300}
    return [
        (
            "regularization",
            "boosting, 200 iteraties (eerste instelling)",
            variant(basis, model__boosting={**boosting, "max_iter": 200}),
        ),
        (
            "regularization",
            "boosting, 200 iteraties, 7 bladeren, minstens 300 per blad",
            variant(basis, model__boosting=small),
        ),
        (
            "weighting",
            "boosting, class_weight balanced",
            variant(basis, model__boosting={**boosting, "class_weight": "balanced"}),
        ),
    ]


def measure_trial(
    o: Setup, question: str, description: str, c: dict, reference: pd.Series | None
) -> tuple[dict, pd.Series]:
    """Eén variant op de validatie, met het 90 %-interval van het verschil met de referentie.

    De eerste variant is de referentie zelf. Geeft de rij en de (eventueel nieuwe) referentie.
    """
    window = c.pop("_window", None) if "_window" in c else None
    r = o.run(c, "validation", "training", "validation", window_months=window)
    error = r["nights"].set_index(["hotel", "night"]).eval("abs(expected - actual)")
    if reference is None:
        reference = error
    # Per nacht: |fout variant| − |fout referentie|. Negatief: de variant doet het beter.
    low, high = bootstrap((error - reference).dropna(), o.cfg["model"]["seed"])
    factor = dispersion_factor(r["nights"])
    t = both(assess(r["nights"], factor, o.cap, o.occupied, c))
    diagnose = booking_diagnostics(r["y"], r["p"])
    row = {
        "question": question,
        "variant": description,
        **{k: t[k] for k in ("mae", "bias", "predicted_actual", "too_many", "mean_k")},
        "euro_per_full_night": t["euro_per_full_night"],
        "walked": t["walked"],
        "auc": diagnose["auc"],
        "brier": diagnose["brier"],
        "train_auc": r["train_auc"],
        "mae_difference": t["mae"] - reference.mean(),
        "interval_low": low,
        "interval_high": high,
        "provable_better": high < 0,
        "factor_city": factor.get("City Hotel"),
        "factor_resort": factor.get("Resort Hotel"),
    }
    logger.info("  %-22s %-38s MAE %.2f", question, description, t["mae"])
    return row, reference


def experiments(o: Setup) -> pd.DataFrame:
    """Elke variant beantwoordt één vraag, tegenover een vaste referentie, op de validatie.

    Een variant vervangt de referentie alleen als ze aantoonbaar beter is: de bovengrens van
    het 90 %-bootstrapinterval van het verschil in absolute fout per nacht ligt onder 0.
    Dezelfde regel als voor de zekerheid (zie `threshold()`).
    """
    basis = with_variant(o.cfg, *CHOSEN)
    trials = [
        ("reference", "boosting without country", basis),
        *window_trials(o, basis),
        *feature_trials(basis),
        *model_trials(basis),
    ]
    rows, reference = [], None
    for question, description, c in trials:
        row, reference = measure_trial(o, question, description, c, reference)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- R10


def euro_per_night(b: dict, o: Setup, confidence: float, cfg: dict | None = None) -> pd.Series:
    """De europroxy van elke volgeboekte nacht, bij een zekerheid."""
    c = b["cfg"] if cfg is None else cfg
    _, n = assess(b["nights"], b["factor"], o.cap, o.occupied, c, confidence, detail=True)
    return n.loc[n["full"], "euro"].reset_index(drop=True)


def bootstrap(difference: pd.Series, seed: int, repetitions: int = 2000) -> tuple[float, float]:
    """90 %-interval van het gemiddelde verschil per nacht, door nachten opnieuw te trekken."""
    rng = np.random.default_rng(seed)
    v = difference.to_numpy()
    means = v[rng.integers(0, len(v), size=(repetitions, len(v)))].mean(axis=1)
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def threshold(saved: dict, o: Setup) -> pd.DataFrame:
    """Elke zekerheid op de validatie, plus het nulbeleid. Hier wordt gekozen.

    Keuzeregel, vooraf vastgelegd: de zekerheid uit de bedragen, w / (r + w). Een andere
    zekerheid vervangt ze alleen als ze binnen de risicogrens blijft én aantoonbaar meer
    oplevert: de ondergrens van het 90 %-bootstrapinterval van het verschil per volle nacht
    ligt boven 0. Met een dertigtal volle nachten is een klein verschil anders toeval.
    """
    b = saved[(*CHOSEN, "validation")]
    current = o.cfg["advice"]["confidence"]
    basis = euro_per_night(b, o, current)
    zero = {"mean_k": 0.0, "euro_per_full_night": 0.0, "too_many": 0.0, "walked": 0.0}
    rows = [{"policy": "nulbeleid (k = 0)", "confidence": np.nan, **zero, "zero_advice": 1.0}]
    columns = [
        "mean_k",
        "euro_per_full_night",
        "too_many",
        "walked",
        "zero_advice",
        "max_advice",
    ]
    for z in confidences_profit_curve(o.cfg):
        t = both(assess(b["nights"], b["factor"], o.cap, o.occupied, b["cfg"], z))
        low, high = bootstrap(euro_per_night(b, o, z) - basis, o.cfg["model"]["seed"])
        rows.append(
            {
                "policy": "current" if np.isclose(z, current) else "candidate",
                "confidence": z,
                **{k: t[k] for k in columns},
                "difference_with_current": t["euro_per_full_night"] - basis.mean(),
                "interval_low": low,
                "interval_high": high,
            }
        )
    out = pd.DataFrame(rows)
    out["within_risk_limit"] = out["too_many"] <= o.cfg["advice"]["risk_limit"]
    out["provable_better"] = out["within_risk_limit"] & (out["interval_low"] > 0)
    return out


# ---------------------------------------------------------------------------------- G4


def recalibrate(nights: pd.DataFrame, scale: dict[str, float]) -> pd.DataFrame:
    """Verwacht × schaal per hotel. Haalt een systematische over- of onderschatting weg."""
    out = nights.copy()
    out["expected"] = out["expected"] * out["hotel"].map(scale)
    return out


def dispersion(saved: dict, o: Setup) -> pd.DataFrame:
    """Drie manieren om de onzekerheid te behandelen, afgesteld op het ene blok en gemeten op
    een later blok. De factor meet nu twee dingen: groepen die samen annuleren, en de bias van
    het model. Herijkt: eerst de bias weg (schaal = echt / verwacht per hotel), dan de factor.

    Blokken: afstemmen op januari-februari, meten op maart (validatie, hier wordt gekozen);
    afstemmen op de hele validatie, meten op de test (alleen rapporteren).
    """
    val = saved[(*CHOSEN, "validation")]["nights"]
    test = saved[(*CHOSEN, "test")]["nights"]
    march = pd.Timestamp(o.g["validation_end"]).replace(day=1)
    blocks = [
        ("validatie: jan-feb → maart", val[val["night"] < march], val[val["night"] >= march]),
        ("test (alleen rapporteren): validatie → test", val, test),
    ]
    rows = []
    for block, tuning, measure in blocks:
        scale = (
            tuning.groupby("hotel")["actual"].sum() / tuning.groupby("hotel")["expected"].sum()
        ).to_dict()
        variants = {
            "geen correctie (factor 1)": (measure, {h: 1.0 for h in scale}),
            "huidig (factor met bias)": (measure, dispersion_factor(tuning)),
            "herijkt (bias weg, dan factor)": (
                recalibrate(measure, scale),
                dispersion_factor(recalibrate(tuning, scale)),
            ),
        }
        for name_variant, (n, factor) in variants.items():
            t = both(assess(n, factor, o.cap, o.occupied, o.cfg))
            rows.append(
                {
                    "block": block,
                    "variant": name_variant,
                    "nights": t["nights"],
                    "factor_city": factor.get("City Hotel"),
                    "factor_resort": factor.get("Resort Hotel"),
                    "bias": t["bias"],
                    "mae": t["mae"],
                    "too_many": t["too_many"],
                    "nominal": 1 - o.cfg["advice"]["confidence"],
                    "mean_k": t["mean_k"],
                    "full_nights": t["full_nights"],
                    "euro_per_full_night": t["euro_per_full_night"],
                    "walked": t["walked"],
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- R11


R_W = [(r, w) for r in (0.3, 0.5, 0.7) for w in (1.0, 2.0, 3.0)]


def robustness(saved: dict, o: Setup) -> pd.DataFrame:
    """Het beleid ligt vast (zekerheid uit de config). Blijft het de moeite bij andere bedragen?"""
    rows = []
    for period, _, _ in RG:
        b = saved[(*CHOSEN, period)]
        for r, w in R_W:
            c = variant(b["cfg"], amounts__r=r, amounts__w=w)
            t = both(assess(b["nights"], b["factor"], o.cap, o.occupied, c))
            rows.append(
                {
                    "period": period,
                    "r": r,
                    "w": w,
                    "confidence": o.cfg["advice"]["confidence"],
                    "euro_per_full_night": t["euro_per_full_night"],
                    "better_dan_zero_policy": t["euro_per_full_night"] > 0,
                }
            )
    return pd.DataFrame(rows)


def scenario_optimum(saved: dict, o: Setup) -> pd.DataFrame:
    """Per r en w mag het beleid opnieuw gekozen worden: de theorie (w / (r + w)) tegenover het
    beste punt op de validatie."""
    b = saved[(*CHOSEN, "validation")]
    confidences = confidences_profit_curve(o.cfg)
    rows = []
    for r, w in R_W:
        c = variant(b["cfg"], amounts__r=r, amounts__w=w)
        euro = {
            z: both(assess(b["nights"], b["factor"], o.cap, o.occupied, c, z))[
                "euro_per_full_night"
            ]
            for z in confidences
        }
        theory = w / (r + w)
        closest = min(confidences, key=lambda z: abs(z - theory))
        best = max(euro, key=euro.get)
        rows.append(
            {
                "r": r,
                "w": w,
                "confidence_theory": theory,
                "euro_at_theorie": euro[closest],
                "confidence_best_validation": best,
                "euro_best_validation": euro[best],
            }
        )
    return pd.DataFrame(rows)


def maximum(saved: dict, o: Setup) -> pd.DataFrame:
    """Het maximum per nacht: een keuze van het hotel om de gast te beschermen, niet van ons."""
    rows = []
    for period, _, _ in RG:
        b = saved[(*CHOSEN, period)]
        for share in (0.05, 0.075, 0.10, None):
            c = variant(b["cfg"], advice__max_share=share)
            t = both(assess(b["nights"], b["factor"], o.cap, o.occupied, c))
            rows.append(
                {
                    "period": period,
                    "max_share": "no" if share is None else share,
                    "mean_k": t["mean_k"],
                    "max_advice": t["max_advice"],
                    "too_many": t["too_many"],
                    "euro_per_full_night": t["euro_per_full_night"],
                    "walked": t["walked"],
                }
            )
    return pd.DataFrame(rows)


MAX_PART1 = 0.05  # het maximum uit deel 1, weggehaald na without_brake.csv
WITHOUT_MAX = None  # geen maximum: k is alleen begrensd door de capaciteit


def without_brake(saved: dict, o: Setup) -> pd.DataFrame:
    """De modellen vergeleken op de europroxy zonder de remmen van het beleid.

    Het maximum van 5 % bindt in City op bijna elke testnacht. Dan beslist het maximum, niet het
    model, en lijken alle modellen even goed. Hier dezelfde beslisregel, met en zonder maximum,
    en met en zonder spreidingsfactor. Zo is te zien wat het model zelf waard is, en welke rem wat
    kost. Een variant is alleen verantwoord als ze binnen de risicogrens blijft.
    """
    rows = []
    for kind, country in VARIANTS:
        if country:
            continue
        for period, _, _ in RG:
            b = saved[(kind, country, period)]
            for maximum_name, share in [
                ("max 5 % (deel 1)", MAX_PART1),
                ("geen maximum", WITHOUT_MAX),
            ]:
                for dispersion_name, factor in [
                    ("dispersion_factor", b["factor"]),
                    ("factor 1", {h: 1.0 for h in b["factor"]}),
                ]:
                    c = variant(b["cfg"], advice__max_share=share)
                    t = both(assess(b["nights"], factor, o.cap, o.occupied, c))
                    rows.append(
                        {
                            "period": period,
                            "model": name(kind, country),
                            "maximum": maximum_name,
                            "dispersion": dispersion_name,
                            "mean_k": t["mean_k"],
                            "too_many": t["too_many"],
                            "euro_per_full_night": t["euro_per_full_night"],
                            "walked": t["walked"],
                            "within_risk_limit": t["too_many"] <= o.cfg["advice"]["risk_limit"],
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- periodegrenzen


def coverage_effect(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wat de dekkingsregel aan de MAE verandert: alle nachten tegenover de volledige.

    Alleen de nachten die wegvallen verschillen; het model en de beslisregel blijven gelijk.
    """
    rows = []
    for min_coverage in (0.0, cfg["evaluation"]["min_coverage"]):
        o = Setup(raw, variant(cfg, evaluation__min_coverage=min_coverage))
        for kind in ("rule_of_thumb", "logreg", "boosting"):
            c = with_variant(o.cfg, kind, False)
            r = o.run(c, "validation", "training", "validation")
            t = both(assess(r["nights"], dispersion_factor(r["nights"]), o.cap, o.occupied, c))
            rows.append(
                {
                    "min_coverage": min_coverage,
                    "model": name(kind, False),
                    "nights": t["nights"],
                    "mae": t["mae"],
                    "bias": t["bias"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- hertraining


def retrain_limit(month_start: pd.Timestamp, cfg: dict) -> pd.Timestamp:
    """De laatste aankomst die mee mag in een hertraining vóór deze maand.

    Zelfde regel als `limits()`: op het eerste beslismoment van de maand (horizon dagen vóór
    de eerste aankomst) moet de afloop gekend zijn, en een no-show ken je pas de dag erna.
    """
    embargo = pd.Timedelta(days=cfg["label"]["horizon_days"] + 1)
    return pd.Timestamp(month_start) - embargo - pd.Timedelta(days=1)


def month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """De eerste dag van elke maand tussen `start` en `end`."""
    return list(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS"))


def predict_per_month(o: Setup, c: dict, period: str) -> tuple[np.ndarray, list[dict]]:
    """Elke maand een nieuw model, geleerd op alles wat op het eerste beslismoment van die
    maand gekend is. Een boeking krijgt de kans van het model van haar aankomstmaand
    (contract A: het beslismoment hangt aan de aankomst)."""
    measure = o.parts[period]
    arrival_measure = arrival_date(measure)
    arrival_everything = arrival_date(o.df)
    p = np.full(len(measure), np.nan)
    models = []
    for month in month_starts(o.g[f"{period}_start"], o.g[f"{period}_end"]):
        limit = retrain_limit(month, o.cfg)
        learn = o.df[arrival_everything <= limit]
        model = build_pipeline(c).fit(*features_and_label(learn, c))
        in_month = (arrival_measure >= month) & (arrival_measure < month + pd.offsets.MonthBegin(1))
        if in_month.any():
            p[in_month.to_numpy()] = predict_probabilities(model, measure[in_month], c)
        models.append({"month": f"{month:%Y-%m}", "learn_tot": limit, "bookings": len(learn)})
    if np.isnan(p).any():
        raise ValueError(f"{period}: niet elke boeking kreeg een kans")
    return p, models


def retraining_rows(
    period: str,
    variant_name: str,
    table: pd.DataFrame,
    factor: dict,
    auc: float,
    difference,
    interval,
) -> list[dict]:
    """De rijen van één variant in één periode, per hotel en voor beide samen."""
    is_variant = variant_name != "vast model (referentie)"
    low, high = interval
    return [
        {
            "period": period,
            "variant": variant_name,
            "hotel": t["hotel"],
            "nights": t["nights"],
            "mae": t["mae"],
            "bias": t["bias"],
            "predicted_actual": t["predicted_actual"],
            "too_many": t["too_many"],
            "mean_k": t["mean_k"],
            "euro_per_full_night": t["euro_per_full_night"],
            "walked": t["walked"],
            "auc": auc,
            "factor": factor.get(t["hotel"], np.nan),
            "mae_difference": difference.mean() if is_variant else 0.0,
            "interval_low": low,
            "interval_high": high,
        }
        for _, t in table.iterrows()
    ]


def retraining(saved: dict, o: Setup, per_month: dict) -> pd.DataFrame:
    """Vraag: verkleint elke maand hertrainen de seizoensbias en de MAE?

    Referentie: het vaste model (geleerd tot het einde van de training, of de hertraining voor
    de test). Variant: per maand opnieuw leren, met hetzelfde embargo. Spreidingsfactor zoals
    in `experiments()`: geschat op de validatie van de variant zelf; voor de test die van de
    validatie. Keuzeregel, vooraf vastgelegd: de variant wordt het beleid als het
    90 %-bootstrapinterval van het verschil in absolute fout per nacht onder 0 ligt én het
    advies binnen de risicogrens blijft. Gekozen wordt op de validatie; de test wordt alleen
    gerapporteerd.
    """
    c = with_variant(o.cfg, *CHOSEN)
    seed = o.cfg["model"]["seed"]
    rows, factor_variant = [], None
    for period, _, _ in RG:
        ref = saved[(*CHOSEN, period)]
        p, nights = per_month[period]
        if period == "validation":
            factor_variant = dispersion_factor(nights)
        error_ref = ref["nights"].set_index(["hotel", "night"]).eval("abs(expected - actual)")
        error_var = nights.set_index(["hotel", "night"]).eval("abs(expected - actual)")
        difference = (error_var - error_ref).dropna()
        for variant_name, n, factor, y_p in [
            ("vast model (referentie)", ref["nights"], ref["factor"], ref["p"]),
            ("elke maand hertrainen", nights, factor_variant, p),
        ]:
            table = assess(n, factor, o.cap, o.occupied, c)
            is_variant = variant_name != "vast model (referentie)"
            interval = bootstrap(difference, seed) if is_variant else (0.0, 0.0)
            auc = roc_auc_score(ref["y"], y_p)
            rows += retraining_rows(period, variant_name, table, factor, auc, difference, interval)
    out = pd.DataFrame(rows)
    out["within_risk_limit"] = out["too_many"] <= o.cfg["advice"]["risk_limit"]
    out["provable_better"] = (out["interval_high"] < 0) & out["within_risk_limit"]
    return out


def month_models(o: Setup) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """Per periode: de kansen van elke maand hertrainen, en de volledige hotel-nachten."""
    c = with_variant(o.cfg, *CHOSEN)
    out = {}
    for period, _, measure in RG:
        p, models = predict_per_month(o, c, measure)
        for m in models:
            logger.info(
                "  %s %s: geleerd tot %s, %d boekingen",
                period,
                m["month"],
                f"{m['learn_tot']:%d-%m-%Y}",
                m["bookings"],
            )
        nights = only_complete(
            per_night(o.parts[measure], p, c, o.g[f"{period}_start"], o.g[f"{period}_end"]),
            o._coverage[period],
            c["evaluation"]["min_coverage"],
        )
        out[period] = (p, nights)
    return out


def retraining_per_month(saved: dict, per_month: dict) -> pd.DataFrame:
    """Bias en MAE per hotel en maand, vast model tegenover elke maand hertrainen."""
    rows = []
    for period, _, _ in RG:
        _, nights = per_month[period]
        for variant_name, n in [
            ("vast model (referentie)", saved[(*CHOSEN, period)]["nights"]),
            ("elke maand hertrainen", nights),
        ]:
            n = n.assign(month=n["night"].dt.to_period("M").astype(str))
            for (hotel, month), group in n.groupby(["hotel", "month"]):
                rows.append(
                    {
                        "period": period,
                        "variant": variant_name,
                        "hotel": hotel,
                        "month": month,
                        "nights": len(group),
                        "mae": (group["expected"] - group["actual"]).abs().mean(),
                        "bias": (group["expected"] - group["actual"]).mean(),
                    }
                )
    return pd.DataFrame(rows)


def write(table: pd.DataFrame, out: Path, file: str) -> None:
    """Schrijf een tabel naar de auditmap en toon ze in de log."""
    table.to_csv(out / file, index=False, float_format="%.4f")
    logger.info("%s\n%s", file, table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# Analyses op de modelvergelijking: elk krijgt (bewaard, o) en geeft één tabel
ANALYSES = {
    "threshold.csv": threshold,
    "dispersion.csv": dispersion,
    "robustness.csv": robustness,
    "scenario_optimum.csv": scenario_optimum,
    "maximum.csv": maximum,
    "without_brake.csv": without_brake,
}


def model_comparison_and_diagnose(o: Setup, out: Path) -> dict:
    """De modelvergelijking en de analyses per nacht, segment en split. Geeft `saved` terug."""
    comparison, saved = model_comparison(o)
    write(
        comparison[comparison["hotel"] == "both"].drop(columns="hotel"),
        out,
        "model_comparison.csv",
    )
    diag = night_diagnosis(saved, o)
    diag.to_csv(out / "night_diagnosis.csv", index=False, float_format="%.4f")
    write(loss_table(saved, o), out, "loss.csv")
    write(segment_night(diag, o), out, "segment_night.csv")
    segment_booking(saved, o).to_csv(out / "segment_booking.csv", index=False, float_format="%.4f")
    write(random_split(o), out, "split.csv")
    return saved


@stop_on_error()
def main() -> None:
    """python -m src.research.experiments: de vergelijking, de experimenten (R9), de analyses."""
    cfg = load_config()
    set_up_logging(cfg, "experiments")
    out = cfg["results"] / "audit"
    out.mkdir(parents=True, exist_ok=True)
    # De modelvergelijking rapporteert ook de test (alleen rapporteren, niets kiezen)
    o = Setup(load_data(cfg["data"]["path"]), cfg, test_toegestaan=True)
    for period in ["validation", "test"]:
        logger.info(
            "%s: aankomst %s tot %s",
            period,
            f"{arrival_date(o.parts[period]).min():%d-%m-%Y}",
            f"{arrival_date(o.parts[period]).max():%d-%m-%Y}",
        )
    saved = model_comparison_and_diagnose(o, out)
    logger.info("Experimenten (validatie)")
    write(experiments(o), out, "experiments.csv")
    for file, analyse in ANALYSES.items():
        write(analyse(saved, o), out, file)
    write(coverage_effect(load_data(cfg["data"]["path"]), cfg), out, "coverage_effect.csv")
    logger.info("Elke maand hertrainen")
    per_month = month_models(o)
    write(retraining(saved, o, per_month), out, "retraining.csv")
    write(retraining_per_month(saved, per_month), out, "retraining_month.csv")
    logger.info("Weggeschreven naar %s", out)


if __name__ == "__main__":
    main()
