"""
Real-EHR demonstration of the counterfactual nature of temporal binning.

This script accompanies the simulation experiments in the paper by reproducing the
"temporal binning leads to counterfactual training data" result (Fig 1) on real
ICU data from MIMIC-IV (patients on insulin infusions, medical-event format).

Because these measurements describe what binning does to the *data* (not to a
trained policy), they require no prospective ground truth and are therefore the
only one of the paper's three experiments that transfers to a retrospective EHR.

We quantify three data-corruption artefacts at 1h / 2h / 3h / 4h binning:

  A. Causal-ordering inversion. Real ICU insulin dosing is reactive: an abnormal
     glucose reading (trigger) is followed by a corrective action (response). With
     observations aggregated over the PRECEDING window and actions over the CURRENT
     window (the paper's convention, which avoids look-ahead bias), a reactive pair
     whose trigger and response fall in the SAME bin is temporally inverted: the
     action is presented at decision epoch p while its trigger only enters the state
     at epoch p+1, so the cause appears to follow the effect. We measure how often
     this happens as a function of bin width.

  B. Masking of glucose excursions. Binning averages observations, so a bin whose
     mean lands in the target range (3.9-10 mmol/L) can hide hypo/hyperglycaemic
     readings from the model - exactly the reward/penalty-relevant states.

  C. Decision collapse and fabrication. The only action is an adjustment to the insulin
     infusion rate. Binning imposes a fictitious regular cadence: some bins swallow
     several distinct rate adjustments (collapse) while others contain none yet still
     become a decision epoch (fabrication).

All glucose values are in mmol/L (target range 3.9-10.0, i.e. 70-180 mg/dL).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_PATH = Path("./encoded_input_data.parquet")
OUT_DIR = Path("./additional_experiment_outputs")

# The only action is an adjustment to the insulin infusion rate (INSULIN_RATE); glucose
# is the sole observation that enters the metrics. Only these two signals are loaded, so
# episode segmentation (gaps > EPISODE_GAP_H) and the grid origin (first event of each
# episode) are defined purely on the events the analysis actually uses - no other
# interventions (boluses, dextrose, carbohydrates) influence the results.
GLUCOSE = "Bedside Glucose"
INSULIN_RATE = "Regular Insulin rate"

COHORT_FEATURES = [GLUCOSE, INSULIN_RATE]

TARGET_LOW = 3.9      # mmol/L, lower bound of euglycaemic / pTIR target range (70 mg/dL)
TARGET_HIGH = 10.0    # mmol/L, upper bound (180 mg/dL)

EPISODE_GAP_H = 24    # a >24h gap in a subject's record starts a new admission/episode
MAX_LATENCY_H = 4     # a reactive response must follow its trigger within this window
BIN_WIDTHS_H = [1, 2, 3, 4]

# Illustrative single-episode trajectory (mirrors Fig 1): an isolated hyperglycaemic
# spike with a reactive insulin escalation in the same 2h bin, which binning inverts.
EXAMPLE_EPISODE = "19716258_6"
EXAMPLE_BIN_H = 2
EXAMPLE_XLIM = (-0.5, 13.5)  # hours since episode start
EXAMPLE_SPIKE_H = 8.5        # the reactive hyperglycaemic spike to annotate

# --- house style for publication-quality figures -------------------------------------
C_GLUCOSE = "#1f4e79"   # deep blue
C_INSULIN = "#c0392b"   # brick red
C_TARGET = "#57a773"    # muted green (euglycaemic band)
C_WIDTHS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]  # panel B series (blue/green/red)
C_DECISION = ["#8172b3", "#e6a01e"]  # panel C series (purple/amber) - distinct from B

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 10,
})


# --------------------------------------------------------------------------------------
# Data loading and episode segmentation
# --------------------------------------------------------------------------------------
def load_cohort() -> pl.DataFrame:
    """Load the insulin-infusion cohort in long medical-event format."""
    return (
        pl.read_parquet(DATA_PATH)
        .filter(pl.col("str_feature").is_in(COHORT_FEATURES))
        # keep only subjects who received an insulin infusion at some point
        .filter((pl.col("str_feature") == INSULIN_RATE).any().over("subject_id"))
        .sort("subject_id", "time", "str_feature")
        .drop("input_id", "feature")
    )


def add_episodes(df: pl.DataFrame) -> pl.DataFrame:
    """Split each subject into admissions/episodes on gaps > EPISODE_GAP_H.

    Admissions cannot be linked directly, so we infer them from large gaps in the
    time column (any activity gap, across all feature types). We add a global
    `episode` key and the episode start time (the grid origin for binning).
    """
    return (
        df.sort("subject_id", "time")
        .with_columns(
            pl.col("time").diff().over("subject_id").dt.total_minutes().alias("_gap_min")
        )
        .with_columns(
            ((pl.col("_gap_min") > EPISODE_GAP_H * 60) | pl.col("_gap_min").is_null())
            .cast(pl.Int64)
            .cum_sum()
            .over("subject_id")
            .alias("_ep_idx")
        )
        .with_columns(
            (pl.col("subject_id").cast(pl.Utf8) + "_" + pl.col("_ep_idx").cast(pl.Utf8))
            .alias("episode")
        )
        .with_columns(pl.col("time").min().over("episode").alias("episode_start"))
        .drop("_gap_min", "_ep_idx")
    )


def bin_index(width_h: int) -> pl.Expr:
    """Bin index of each event within its episode, on a fixed grid from episode_start."""
    minutes = (pl.col("time") - pl.col("episode_start")).dt.total_minutes()
    return (minutes // (width_h * 60)).alias("bin")


# --------------------------------------------------------------------------------------
# Event extraction
# --------------------------------------------------------------------------------------
def glucose_events(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("str_feature") == GLUCOSE).select(
        "episode", "episode_start", "time", "value"
    )


def rate_decisions(df: pl.DataFrame) -> pl.DataFrame:
    """Discrete insulin actions: each adjustment of the infusion rate.

    Under the rate-only action definition this is the sole decision channel; an
    adjustment is any rate event whose value differs from the previous one (a start
    from 0, an increase, a decrease, or a stop). Boluses, dextrose, and carbohydrates
    are treated as observations, not actions.
    """
    return (
        insulin_rate_changes(df)
        .filter(pl.col("is_increase") | pl.col("is_decrease"))
        .select("episode", "episode_start", "time")
    )


def insulin_rate_changes(df: pl.DataFrame) -> pl.DataFrame:
    """Rate events tagged as escalation (increase) or de-escalation (decrease).

    The previous rate defaults to 0 at episode start, so starting an infusion counts
    as an escalation and stopping it counts as a de-escalation.
    """
    return (
        df.filter(pl.col("str_feature") == INSULIN_RATE)
        .sort("episode", "time")
        .with_columns(
            pl.col("value").shift(1, fill_value=0.0).over("episode").alias("_prev")
        )
        .with_columns(
            (pl.col("value") > pl.col("_prev")).alias("is_increase"),
            (pl.col("value") < pl.col("_prev")).alias("is_decrease"),
        )
    )


def escalation_events(df: pl.DataFrame) -> pl.DataFrame:
    """Insulin escalations: a rate increase (the corrective action for hyperglycaemia)."""
    return (
        insulin_rate_changes(df)
        .filter(pl.col("is_increase"))
        .select("episode", "episode_start", "time")
        .sort("episode", "time")
    )


def deescalation_events(df: pl.DataFrame) -> pl.DataFrame:
    """Insulin de-escalations: a rate decrease / stop (the corrective action for
    hypoglycaemia). Dextrose and carbohydrate rescue are treated as observations."""
    return (
        insulin_rate_changes(df)
        .filter(pl.col("is_decrease"))
        .select("episode", "episode_start", "time")
        .sort("episode", "time")
    )


# --------------------------------------------------------------------------------------
# Metric A: causal-ordering inversion
# --------------------------------------------------------------------------------------
def reactive_pairs(
    responses: pl.DataFrame, glucose: pl.DataFrame, trigger: str
) -> pl.DataFrame:
    """Pair each response action with its most recent preceding glucose reading.

    The only action is an adjustment to the insulin rate, so a response is a rate
    increase (for 'hyper') or a rate decrease / stop (for 'hypo'). A pair is a genuine
    reactive trigger->response if that glucose was recorded within MAX_LATENCY_H before
    the action and satisfies the trigger condition ('hyper': > TARGET_HIGH, or 'hypo':
    < TARGET_LOW).
    """
    g = glucose.select(
        "episode", pl.col("time").alias("trig_time"), pl.col("value").alias("trig_glucose")
    ).sort("trig_time")
    resp = responses.select("episode", "episode_start", pl.col("time").alias("act_time")).sort(
        "act_time"
    )

    paired = resp.join_asof(
        g, left_on="act_time", right_on="trig_time", by="episode", strategy="backward"
    ).drop_nulls("trig_time")

    latency_min = (pl.col("act_time") - pl.col("trig_time")).dt.total_minutes()
    cond = pl.col("trig_glucose") > TARGET_HIGH if trigger == "hyper" else pl.col(
        "trig_glucose"
    ) < TARGET_LOW

    return (
        paired.filter((latency_min <= MAX_LATENCY_H * 60) & cond)
        .with_columns(latency_min.alias("latency_min"))
    )


def inversion_rate(pairs: pl.DataFrame, width_h: int) -> dict:
    """Fraction of reactive pairs whose trigger and response fall in the same bin.

    Same-bin => the action is presented one decision epoch before its trigger enters
    the state (see module docstring), i.e. a causal inversion.
    """
    width_min = width_h * 60
    origin = pl.col("episode_start")
    trig_bin = ((pl.col("trig_time") - origin).dt.total_minutes() // width_min)
    act_bin = ((pl.col("act_time") - origin).dt.total_minutes() // width_min)
    tagged = pairs.with_columns((trig_bin == act_bin).alias("inverted"))
    n = tagged.height
    inv = int(tagged["inverted"].sum())
    return {"width_h": width_h, "n_pairs": n, "n_inverted": inv, "inversion_rate": inv / n if n else float("nan")}


# --------------------------------------------------------------------------------------
# Metric B: masking of glucose excursions
# --------------------------------------------------------------------------------------
def excursion_masking(glucose: pl.DataFrame, width_h: int) -> dict:
    """Fraction of bins containing an out-of-range reading whose MEAN lands in range."""
    binned = (
        glucose.with_columns(bin_index(width_h))
        .group_by("episode", "bin")
        .agg(
            (pl.col("value") < TARGET_LOW).any().alias("has_hypo"),
            (pl.col("value") > TARGET_HIGH).any().alias("has_hyper"),
            pl.col("value").mean().alias("mean_glucose"),
        )
        .with_columns(
            (pl.col("has_hypo") | pl.col("has_hyper")).alias("has_excursion"),
            (pl.col("mean_glucose").is_between(TARGET_LOW, TARGET_HIGH)).alias("mean_in_range"),
        )
    )

    def frac(flag: str) -> tuple[int, int]:
        sub = binned.filter(pl.col(flag))
        return sub.height, int((sub["mean_in_range"]).sum())

    n_exc, masked_exc = frac("has_excursion")
    n_hypo, masked_hypo = frac("has_hypo")
    n_hyper, masked_hyper = frac("has_hyper")
    return {
        "width_h": width_h,
        "n_excursion_bins": n_exc,
        "excursion_masking_rate": masked_exc / n_exc if n_exc else float("nan"),
        "hypo_masking_rate": masked_hypo / n_hypo if n_hypo else float("nan"),
        "hyper_masking_rate": masked_hyper / n_hyper if n_hyper else float("nan"),
    }


# --------------------------------------------------------------------------------------
# Metric C: decision collapse and fabrication
# --------------------------------------------------------------------------------------
def decision_collapse(decisions: pl.DataFrame, width_h: int) -> dict:
    """Over-aggregation and fabrication of insulin rate adjustments under binning."""
    binned = decisions.with_columns(bin_index(width_h))

    # Occupied bins: how many distinct rate adjustments land together in one bin.
    per_bin = binned.group_by("episode", "bin").agg(pl.len().alias("n_events"))
    n_occupied = per_bin.height
    n_collapsed = int((per_bin["n_events"] >= 2).sum())
    mean_events = float(per_bin["n_events"].mean())

    # Fabricated decisions: bins spanning the rate-active window of an episode that
    # contain NO real rate adjustment, yet become a decision epoch in the binned MDP.
    span = binned.group_by("episode").agg(
        pl.col("bin").min().alias("first"), pl.col("bin").max().alias("last")
    )
    total_bins_in_span = int((span["last"] - span["first"] + 1).sum())
    n_empty = total_bins_in_span - n_occupied

    return {
        "width_h": width_h,
        "occupied_bins": n_occupied,
        "collapse_rate": n_collapsed / n_occupied if n_occupied else float("nan"),
        "mean_decisions_per_occupied_bin": mean_events,
        "fabricated_decision_rate": n_empty / total_bins_in_span if total_bins_in_span else float("nan"),
    }


# --------------------------------------------------------------------------------------
# Illustrative single-patient trajectory (mirrors Fig 1)
# --------------------------------------------------------------------------------------
def _panel(ax, gdf, rdf, marker: str):
    """Draw one glucose (left) + insulin (right) panel and return the twin axis."""
    ax.axhspan(TARGET_LOW, TARGET_HIGH, color=C_TARGET, alpha=0.12, zorder=0,
               label="Target range")
    ax.plot(gdf["h"], gdf["value"], marker + "-", color=C_GLUCOSE, ms=5, lw=1.8,
            zorder=3, label="Glucose")
    ax.set_ylabel("Glucose (mmol/L)", color=C_GLUCOSE)
    ax.tick_params(axis="y", labelcolor=C_GLUCOSE)
    ax.set_ylim(2, 20)
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.step(rdf["h"], rdf["value"], where="post", color=C_INSULIN, lw=2.0, zorder=2,
             label="Insulin rate")
    ax2.set_ylabel("Insulin rate (U/hr)", color=C_INSULIN)
    ax2.tick_params(axis="y", labelcolor=C_INSULIN)
    ax2.set_ylim(bottom=0)
    ax2.spines["top"].set_visible(False)
    return ax2


def draw_example(ax_raw, ax_bin, df: pl.DataFrame, episode: str, width_h: int,
                 *, annotate: bool = True) -> None:
    """Draw the MIMIC raw + binned example trajectory into the given axes.

    The binned observation (preceding window) is drawn at the bin's right edge and the
    binned action (current window) at its left edge, i.e. at their true decision-epoch
    positions - which is what makes the same-bin inversion visible.
    """
    e = df.filter(pl.col("episode") == episode)
    start = e["episode_start"][0]

    def hours(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(
            ((pl.col("time") - start).dt.total_minutes() / 60).alias("h")
        ).sort("h")

    gluc = hours(e.filter(pl.col("str_feature") == GLUCOSE))
    rate = hours(e.filter(pl.col("str_feature") == INSULIN_RATE))

    def binned_obs(frame: pl.DataFrame) -> pl.DataFrame:
        # observation = mean of readings in the PRECEDING window -> drawn at bin right edge
        return (
            frame.with_columns((pl.col("h") // width_h).alias("b"))
            .group_by("b")
            .agg(pl.col("value").mean().alias("value"))
            .with_columns((pl.col("b") * width_h + width_h).alias("h"))
            .sort("h")
        )

    def binned_rate(frame: pl.DataFrame, end_h: float) -> pl.DataFrame:
        # action = TIME-WEIGHTED mean of the piecewise-constant (carry-forward) rate over
        # the CURRENT window -> drawn at bin left edge. This treats the infusion as the
        # step signal it is, so bins with no rate event still carry the held rate (rather
        # than being dropped and interpolated across).
        hs, vs = frame["h"].to_numpy(), frame["value"].to_numpy()
        grid = np.arange(0, end_h, 1 / 60)                 # 1-minute resolution
        idx = np.searchsorted(hs, grid, side="right") - 1  # last event at/before each point
        held = np.where(idx >= 0, vs[np.clip(idx, 0, None)], 0.0)
        b = (grid // width_h).astype(int)
        agg = (
            pl.DataFrame({"b": b, "value": held})
            .group_by("b").agg(pl.col("value").mean()).sort("b")
            .with_columns((pl.col("b") * width_h).alias("h"))
        )
        return agg

    end_h = max(gluc["h"].max(), rate["h"].max())
    gluc_b, rate_b = binned_obs(gluc), binned_rate(rate, end_h)

    # The inverted pair: the reactive hyperglycaemic spike and the insulin escalation it
    # triggered, which share bin [bin_lo, bin_hi).
    spike = gluc.with_columns((pl.col("h") - EXAMPLE_SPIKE_H).abs().alias("_d")).sort("_d").row(0, named=True)
    spike_h, spike_v = spike["h"], spike["value"]
    esc_h, esc_v = rate.filter(pl.col("h") >= spike_h - 0.5).sort("h").select("h", "value").row(0)
    bin_lo = (spike_h // width_h) * width_h
    bin_hi = bin_lo + width_h
    g_edge = gluc_b.filter(pl.col("h") == bin_hi)["value"][0]   # obs, drawn at right edge
    r_edge = rate_b.filter(pl.col("h") == bin_lo)["value"][0]   # action, drawn at left edge

    a2_raw = _panel(ax_raw, gluc, rate, "o")
    a2_bin = _panel(ax_bin, gluc_b, rate_b, "s")
    ax_raw.set_title("Natural trajectory", loc="left")
    ax_bin.set_title(f"After {width_h}h temporal binning", loc="left")
    for ax in (ax_raw, ax_bin):  # highlight the bin that swallows the reactive pair
        ax.axvspan(bin_lo, bin_hi, color="#f2c14e", alpha=0.22, zorder=0)
        ax.set_xlim(*EXAMPLE_XLIM)

    if not annotate:
        return

    box = dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.95)

    def label(ax, text, xy, xytext, color, rad):
        # neutral grey arrows so they read as callouts, not as data traces
        ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=9.5, ha="center",
                    va="center", bbox=box, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color="0.4",
                                    connectionstyle=f"arc3,rad={rad}",
                                    shrinkA=6, shrinkB=4))

    # Raw: correct causal order -- glucose spikes, THEN insulin is escalated.
    label(ax_raw, "① glucose spikes", (spike_h, spike_v), (5.9, 18.9), C_GLUCOSE, -0.15)
    label(a2_raw, "② insulin escalated", (esc_h, esc_v), (10.6, 6.4), C_INSULIN, 0.2)
    # Binned: reversed order -- the action (left edge) now precedes its own trigger,
    # whose averaged observation only appears one decision epoch later (right edge).
    label(a2_bin, "① insulin escalated", (bin_lo, r_edge), (6.0, 6.4), C_INSULIN, -0.2)
    label(ax_bin, "② glucose rises\n(one epoch later)", (bin_hi, g_edge), (12.0, 17.2),
          C_GLUCOSE, -0.15)


def _trajectory_legend(fig, **kwargs) -> None:
    handles = [
        plt.Line2D([], [], color=C_GLUCOSE, marker="o", label="Glucose"),
        plt.Line2D([], [], color=C_INSULIN, lw=2, label="Insulin rate"),
        matplotlib.patches.Patch(color=C_TARGET, alpha=0.12, label="Target range"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, **kwargs)


def plot_example_trajectory(df: pl.DataFrame, episode: str, width_h: int) -> None:
    """Single-dataset version: MIMIC raw vs binned, annotating a causal inversion."""
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)
    draw_example(axes[0], axes[1], df, episode, width_h)
    axes[1].set_xlabel("Time since episode start (hours)")
    _trajectory_legend(fig, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    out = OUT_DIR / f"mimic_example_trajectory_{episode}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


def _load_sim_module():
    """Import the sibling src_glucose script (same filename) under a distinct name."""
    import importlib.util

    sim_path = Path(__file__).resolve().parent.parent / "src_glucose" / "run_additional_experiments.py"
    spec = importlib.util.spec_from_file_location("sim_experiments", sim_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plot_combined_trajectory(df: pl.DataFrame, episode: str, width_h: int) -> None:
    """Two-dataset version: MIMIC (left) and UVA/Padova simulated (right), each as a
    raw (top) vs binned (bottom) pair, sharing the same annotated-inversion layout."""
    sim = _load_sim_module()
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.6), sharex="col")
    draw_example(axes[0, 0], axes[1, 0], df, episode, width_h)
    sim.draw_example(axes[0, 1], axes[1, 1])

    for col, letter, header in [(0, "A", "MIMIC-IV (real ICU)"),
                                (1, "B", "UVA/Padova (simulated)")]:
        axes[1, col].set_xlabel("Time since episode start (hours)")
        axes[0, col].annotate(header, xy=(0.5, 1.13), xycoords="axes fraction",
                              ha="center", va="bottom", fontsize=15, fontweight="bold")
        # bold panel letter at the top-left, above the y-axis
        axes[0, col].annotate(letter, xy=(-0.1, 1.11), xycoords="axes fraction",
                              ha="left", va="bottom", fontsize=20, fontweight="bold")
    # shared legend, including the carbohydrate marker used in the simulated panel
    handles = [
        plt.Line2D([], [], color=C_GLUCOSE, marker="o", label="Glucose"),
        plt.Line2D([], [], color=C_INSULIN, lw=2, label="Insulin rate"),
        plt.Line2D([], [], color=sim.C_CARB, marker="D", lw=0, label="Carbohydrate intake"),
        matplotlib.patches.Patch(color=C_TARGET, alpha=0.12, label="Target range"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), frameon=True)
    fig.tight_layout()
    out = OUT_DIR / "combined_example_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


def _series(ax, widths, ys, color, marker, label):
    ax.plot(widths, ys, marker=marker, color=color, lw=2, ms=7, label=label)


def plot_metric_curves(inv_all, mask, collapse) -> None:
    """Summary figure: inversion, masking, and collapse vs bin width."""
    w = BIN_WIDTHS_H
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    _series(axes[0], w, [r["inversion_rate"] for r in inv_all], "black", "o", None)
    axes[0].set_title("A  Causal-ordering inversion", loc="left")
    axes[0].set_ylabel("Reactive pairs inverted", labelpad=-1)

    _series(axes[1], w, [r["excursion_masking_rate"] for r in mask], C_WIDTHS[0], "o", "Any event")
    _series(axes[1], w, [r["hypo_masking_rate"] for r in mask], C_WIDTHS[3], "s", "Hypoglycaemia")
    _series(axes[1], w, [r["hyper_masking_rate"] for r in mask], C_WIDTHS[2], "^", "Hyperglycaemia")
    axes[1].set_title("B  Glucose events hidden by binning", loc="left")
    axes[1].set_ylabel("Proportion of events hidden", labelpad=-1)

    _series(axes[2], w, [r["collapse_rate"] for r in collapse], C_DECISION[0], "o", None)
    axes[2].set_title("C  Decision collapse", loc="left")
    axes[2].set_ylabel("Bins collapsing $\\geq$2 decisions", labelpad=-1)

    axes[1].legend(loc=(0.08, 0.78), frameon=True)  # only panel B has multiple series
    for ax in axes:
        ax.set_xlabel("Bin width (hours)")
        ax.set_xticks(w)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.tight_layout(w_pad=1.0)
    out = OUT_DIR / "mimic_binning_metrics.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cohort ...")
    df = add_episodes(load_cohort())
    n_subj = df["subject_id"].n_unique()
    n_ep = df["episode"].n_unique()
    print(f"  {df.height:,} events | {n_subj:,} subjects | {n_ep:,} episodes")

    gluc = glucose_events(df)
    decisions = rate_decisions(df)
    esc = escalation_events(df)
    deesc = deescalation_events(df)

    hyper_pairs = reactive_pairs(esc, gluc, trigger="hyper")
    hypo_pairs = reactive_pairs(deesc, gluc, trigger="hypo")
    print(
        f"  reactive pairs: hyper->rate-increase {hyper_pairs.height:,} "
        f"(median latency {hyper_pairs['latency_min'].median():.0f} min) | "
        f"hypo->rate-decrease {hypo_pairs.height:,} "
        f"(median latency {hypo_pairs['latency_min'].median():.0f} min)"
    )

    all_pairs = pl.concat([hyper_pairs, hypo_pairs])  # pooled for the headline inversion line
    inv_all = [inversion_rate(all_pairs, w) for w in BIN_WIDTHS_H]
    inv_hyper = [inversion_rate(hyper_pairs, w) for w in BIN_WIDTHS_H]
    inv_hypo = [inversion_rate(hypo_pairs, w) for w in BIN_WIDTHS_H]
    mask = [excursion_masking(gluc, w) for w in BIN_WIDTHS_H]
    collapse = [decision_collapse(decisions, w) for w in BIN_WIDTHS_H]

    # Assemble a tidy results table.
    rows = []
    for w_i, w in enumerate(BIN_WIDTHS_H):
        rows.append({
            "bin_width_h": w,
            "inversion_all": inv_all[w_i]["inversion_rate"],
            "inversion_hyper": inv_hyper[w_i]["inversion_rate"],
            "inversion_hypo": inv_hypo[w_i]["inversion_rate"],
            "excursion_masking": mask[w_i]["excursion_masking_rate"],
            "hypo_masking": mask[w_i]["hypo_masking_rate"],
            "hyper_masking": mask[w_i]["hyper_masking_rate"],
            "decision_collapse": collapse[w_i]["collapse_rate"],
            "fabricated_decisions": collapse[w_i]["fabricated_decision_rate"],
        })
    results = pl.DataFrame(rows)
    with pl.Config(tbl_cols=-1, float_precision=3):
        print("\nResults (fraction of events/bins affected, by bin width):")
        print(results)
    results.write_csv(OUT_DIR / "mimic_binning_metrics.csv")
    print(f"  saved {OUT_DIR / 'mimic_binning_metrics.csv'}")

    print("\nFigures ...")
    plot_metric_curves(inv_all, mask, collapse)
    plot_example_trajectory(df, EXAMPLE_EPISODE, EXAMPLE_BIN_H)
    plot_combined_trajectory(df, EXAMPLE_EPISODE, EXAMPLE_BIN_H)
    print("Done.")


if __name__ == "__main__":
    main()
