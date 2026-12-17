import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd
import numpy as np


BASE_FONT_SIZE = 6.5
plt.rcParams.update({
    'font.size': BASE_FONT_SIZE,
    'axes.labelsize': BASE_FONT_SIZE,  # = figure.labelsize
    'figure.labelsize': BASE_FONT_SIZE,  # supxlabel default 1.2x
    'lines.linewidth': 0.6,
    'axes.linewidth': 0.3,
    'grid.linewidth': 0.3,
    'xtick.major.width': 0.3,
    'ytick.major.width': 0.3,
    'patch.linewidth': 0.4,
    'savefig.dpi': 300,  # rasterized layers only
    'pdf.fonttype': 42,  # TrueType (Type 3 badly rendered in Canva)
})
plt.style.use('seaborn-v0_8-colorblind')

# Overleaf: textwidth 7in, columnwidth ~3.3in -> figsize = real size
TEXT_WIDTH = 7.0  # figure*
FIG_HEIGHT = 2.5

INSET_FONT_SIZE = BASE_FONT_SIZE * 0.85


def iter_to_sec(x):
    return x / 60

def sec_to_iter(x):
    return x * 60

def conc2size(x):
    return 1 / x

size2conc = conc2size


###### DATA LOADING ######

def _csv_base(topo, kappa, N=19, tr=0.01, tp=256, rp=256, tmax=None):
    """path prefix of a run series (+ _{trial}.csv). tmax: _tmax{tmax} tag (15 = com-fast)"""
    if topo == "moving":
        return f"raw-data/banshee_moving_60Hz_N{N}_psend0.2_kappa{kappa}_tr{tr}_tp{tp}_rp{rp}"
    tmax_tag = f"_tmax{tmax}" if tmax is not None else ""
    return f"raw-data/banshee_{topo}_60Hz_N{N}_psend0.2{tmax_tag}_kappa{kappa}"

def _runs(base, n_trials=10):
    """(trial, df) for each existing {base}_{1..n_trials}.csv"""
    for trial in range(1, n_trials + 1):
        try:
            yield trial, pd.read_csv(f"{base}_{trial}.csv")
        except (FileNotFoundError, pd.errors.EmptyDataError):
            continue


###### PER-RUN METRICS ######

def _static_converged_point(df):
    """static: (C, effective_msg) at the 1st timestep from which all robots agree on round(1/C), None if never"""
    t_conv, point = 0, None
    for t, group in df.iloc[::-1].groupby("timestep", sort=False):
        values = group["concentration"].to_numpy()
        if len(values) < 3:
            continue
        estimates = np.round(1 / values).astype(int)
        if not np.all(estimates == estimates[0]):
            break
        t_conv = t
        point = (float(np.average(values)), float(np.average(group["effective_msg"].to_numpy())))
    return point if t_conv != 0 else None

def _stabilization_time(t, c, rel_tol=0.05, ref_frac=0.1):
    """1st timestep after which 1/C stays within rel_tol of the run's own final value
    (median over last ref_frac), NaN if the last sample is out. runs stopped by hand once stable"""
    order = np.argsort(t, kind="stable")
    t, c = np.asarray(t)[order], np.asarray(c)[order]
    with np.errstate(divide="ignore"):
        size = 1 / c
    ref = np.median(size[t >= t[-1] - ref_frac * (t[-1] - t[0])])
    bad = np.abs(size / ref - 1) > rel_tol
    if bad[-1]:
        return np.nan
    bad_idx = np.nonzero(bad)[0]
    i = bad_idx[-1] + 1 if bad_idx.size else 0
    return t[i]

def _stabilization_times(base, n_trials=10, **kwargs):
    """_stabilization_time for each run"""
    return np.asarray([_stabilization_time(df["timestep"].to_numpy(), df["concentration"].to_numpy(), **kwargs)
                       for _, df in _runs(base, n_trials)], dtype=float)

def _final_sizes(df, last_only=True, ref_frac=0.05):
    """final size estimate (1/C) per robot: last value (static) or median over last ref_frac (mobile, noisy)"""
    if last_only:
        last = df.sort_values("timestep", kind="stable").groupby("robot_id")["concentration"].last()
    else:
        t = df["timestep"]
        last = df[t >= t.max() - ref_frac * (t.max() - t.min())].groupby("robot_id")["concentration"].median()
    with np.errstate(divide="ignore"):
        return 1 / last


###### SHARED AXIS HELPERS ######

def _set_y_range(ax, N, zoomed):
    """zoomed: around 1/N (N-2..N+1), else [0, 1]"""
    if zoomed:
        yticks = [1/(N-2), 1/(N-1), 1/N, 1/(N+1)]
        ax.set_yticks(yticks, [f"{yt:.3f}" for yt in yticks])
        ax.set_ylim(bottom=1/(N+1.5), top=1/(N-2.5))
    else:
        ax.set_ylim(bottom=-0.001, top=1.0)

def _style_panel(ax, N, zoomed, show_yL, show_yR):
    """y range, labels (conc. left / size right), grid"""
    _set_y_range(ax, N, zoomed)
    ax.set_ylabel("Concentration" if show_yL else "")
    if not show_yL:
        # length=0 rather than set_yticks([]) to keep the grid
        ax.tick_params(axis='y', labelleft=False, length=0)
    if show_yR:
        secay = ax.secondary_yaxis('right', functions=(conc2size, size2conc))
        secay.set_yticks([N-2, N-1, N, N+1] if zoomed else [1, 2, 3, 5, N])
        secay.set_ylabel("Size estimation")
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')

def _style_inset(ins, ax, N, inset_sizes=None):
    """zoomed copy of the panel, inset_sizes = size ticks (default N-2..N+2)"""
    if inset_sizes is None:
        inset_sizes = [N-2, N-1, N, N+1, N+2]
        yticks = [1/(N-2), 1/(N-1), 1/N, 1/(N+1)]
    else:
        yticks = [1/s for s in inset_sizes]
    ins.set_xlim(ax.get_xlim())
    ins.set_ylim(bottom=1/(max(inset_sizes)+0.5), top=1/(min(inset_sizes)-0.5))
    ins.set_yticks(yticks, [f"{yt:.3f}" for yt in yticks])
    ins.set_xticks(_xticks(ins.get_xlim()[1], max_intervals=2))
    ins.xaxis.set_major_formatter(_XFMT)
    ins.tick_params(axis='both', which='major', labelsize=INSET_FONT_SIZE)
    ins_secay = ins.secondary_yaxis('right', functions=(conc2size, size2conc))
    ins_secay.set_yticks(inset_sizes)
    ins_secay.tick_params(axis='y', which='major', labelsize=INSET_FONT_SIZE)

# x in timesteps (60/s), ticks in s
_XTICK_STEPS_S = [10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000]
_XFMT = ticker.FuncFormatter(lambda x, _: f"{iter_to_sec(x):g}")

def _xticks(xmax, max_intervals=5):
    """ticks (steps) at round secs, <= max_intervals"""
    xmax_s = iter_to_sec(xmax)
    step = next((st for st in _XTICK_STEPS_S if np.ceil(xmax_s / st) <= max_intervals), _XTICK_STEPS_S[-1])
    return sec_to_iter(np.arange(0, xmax_s + 1e-9, step))

def _apply_common_xaxis(ax, xmax):
    """xlim 0..xmax (steps), ticks in s, same for the inset"""
    ax.set_xlim(0, xmax)
    ax.set_xticks(_xticks(xmax))
    ax.xaxis.set_major_formatter(_XFMT)
    ins = ax.convergence_inset
    if ins is not None:
        ins.set_xlim(0, xmax)
        ins.set_xticks(_xticks(xmax, max_intervals=2))
        ins.xaxis.set_major_formatter(_XFMT)

def _mark_stabilization(ax, times):
    """median stabilization time (dotted line) + IQR band + median label in s"""
    times = times[~np.isnan(times)]
    if times.size == 0:
        return
    q25, q50, q75 = np.percentile(times, [25, 50, 75])
    for a in (ax, ax.convergence_inset):
        if a is None:
            continue
        a.axvspan(q25, q75, color="0.3", alpha=0.12, linewidth=0, zorder=0)
        a.axvline(q50, color="0.2", ls=":", lw=1.0, zorder=5)
    ax.text(q50, 0.10, f"{iter_to_sec(q50):.0f} s", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=BASE_FONT_SIZE, color="0.2", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


###### PANELS ######

def _draw_convergence_panel(ax, kappa, topology, N, mode, show_yL, show_yR):
    """static: all runs (faint) + median per robot (thick)
    mode: "wide" [0,1], "zoomed" around 1/N, "wide_insert" (wide + zoomed inset)"""
    assert mode in ("wide", "zoomed", "wide_insert"), f"unknown mode {mode}"
    colors = sns.color_palette("colorblind", n_colors=N)

    ins = ax.inset_axes([0.30, 0.55, 0.4, 0.4]) if mode == "wide_insert" else None
    ax.convergence_inset = ins
    targets = (ax, ins) if ins is not None else (ax,)

    robot_data = {}
    xmax = 0
    for _, df in _runs(_csv_base(topology, kappa, N)):
        for idx, robot_id in enumerate(np.unique(df["robot_id"])):
            sub = df[df["robot_id"] == robot_id]
            steps, concentrations = sub["timestep"], sub["concentration"]
            xmax = max(xmax, steps.max())
            robot_data.setdefault(robot_id, []).append(concentrations)
            for a in targets:
                a.plot(steps, concentrations, color=colors[idx], alpha=0.2, rasterized=True)

    for idx, (robot_id, arrs) in enumerate(sorted(robot_data.items())):
        # runs of != lengths: pad w/ last value
        max_len = max(a.shape[0] for a in arrs)
        stacked = np.array([np.pad(np.asarray(a), (0, max_len - a.shape[0]), mode="edge") for a in arrs])
        median_series = np.nanmedian(stacked, axis=0)
        x = np.arange(median_series.size)
        ax.plot(x, median_series, color=colors[idx], linewidth=1.2, label=f"{idx+1}")
        if ins is not None:
            ins.plot(x, median_series, color=colors[idx], linewidth=1.2)

    for a in targets:
        a.axhline(1.0/(N-0.5), color="black", ls="--")
        a.axhline(1.0/(N+0.5), color="black", ls="--")
    ax.set_title(f"κ = {kappa}")

    # hand-picked crops
    xmax = {("hexa", 0.2): 9000, ("hexa", 0.5): 8000, ("hexa", 0.9): 6000}.get((topology, kappa), xmax)
    ax.set_xlim(left=0, right=xmax)
    ax.set_xticks(_xticks(xmax))
    ax.xaxis.set_major_formatter(_XFMT)

    _style_panel(ax, N, mode == "zoomed", show_yL, show_yR)
    if ins is not None:
        _style_inset(ins, ax, N)
    if topology == "annulus":
        ax.set_xlabel("Time (s)")

def _draw_pooled_panel(ax, kappa, N, tr=0.01, tp=256, rp=256, limited=True, n_trials=10, bin_width=600,
                       min_samples=4, show_yL=True, show_yR=True, show_inset=None, inset_sizes=None):
    """mobile: all runs pooled (grey samples) + median & IQR per time bin (no robot id)
    limited=False: [0,1] + zoomed inset by default. -> (n_loaded, steps, centers, edges)"""
    if show_inset is None:
        show_inset = not limited
    ins = ax.inset_axes([0.30, 0.55, 0.4, 0.4]) if show_inset else None
    ax.convergence_inset = ins
    targets = (ax, ins) if ins is not None else (ax,)

    base = _csv_base("moving", kappa, N, tr, tp, rp)
    runs = [df for _, df in _runs(base, n_trials)]
    n_loaded = len(runs)
    if n_loaded == 0:
        raise FileNotFoundError(f"No run found matching {base}_*.csv")
    steps = np.concatenate([df["timestep"].to_numpy() for df in runs])
    concs = np.concatenate([df["concentration"].to_numpy() for df in runs])

    # median & IQR per bin
    edges = np.arange(0, steps.max() + bin_width, bin_width)
    centers, quartiles = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = concs[(steps >= lo) & (steps < hi)]
        if sel.size >= min_samples:
            centers.append((lo + hi) / 2)
            quartiles.append(np.percentile(sel, [25, 50, 75]))
    centers = np.asarray(centers)
    q25, q50, q75 = np.asarray(quartiles).T

    for a in targets:
        main = a is ax
        a.scatter(steps, concs, color="0.55", alpha=0.18, s=3, linewidths=0, rasterized=True, zorder=1)
        a.fill_between(centers, q25, q75, color="tab:red", alpha=0.20, linewidth=0, zorder=2,
                       label="IQR" if main else None)
        a.plot(centers, q50, color="tab:red", lw=1.6, zorder=3, label="Median" if main else None)
        a.axhline(1.0 / (N - 0.5), color="black", ls="--", lw=0.8, zorder=4)
        a.axhline(1.0 / (N + 0.5), color="black", ls="--", lw=0.8, zorder=4)

    # hand-picked crops
    ax.set_xlim(left=0, right={0.1: 10000, 0.5: 6000, 0.9: 6000}.get(kappa, steps.max()))

    _style_panel(ax, N, limited, show_yL, show_yR)
    if ins is not None:
        _style_inset(ins, ax, N, inset_sizes)
        # below the inset
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.42), handletextpad=0.5)
    else:
        ax.legend(loc='upper right', handletextpad=0.5)

    return n_loaded, steps, centers, edges


###### FIGURES ######

def plot_scatter_plots(kappas, topologies=["annulus", "hexa"], N=19, scale_kappa=False,
                       tr=0.01, tp=256, rp=256, speed_metric=None):
    """final concentration (left) and convergence speed (right) per kappa & topo
    moving-fast = moving w/ tp=1023, rp=350. moving: C = mean of per-robot medians over last 5%, no effective_msg
    speed_metric: "effective_msg" (static only), "time" (s), "timesteps", None -> "time" if moving else "effective_msg"
    """
    has_moving = any(t.startswith("moving") for t in topologies)
    if speed_metric is None:
        speed_metric = "time" if has_moving else "effective_msg"
    speed_col = {"effective_msg": "effective_msg", "time": "time_s", "timesteps": "timesteps"}.get(speed_metric)
    assert speed_col is not None, f"unknown speed_metric {speed_metric}"

    fig, (axC, axT) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, FIG_HEIGHT), layout="tight")
    labels = [str(kappa) for kappa in kappas]
    colorblind = sns.color_palette("colorblind", n_colors=10)
    # = TOPO_COLOR_IDX in graph-simulations/read_feather.py
    topo_color_idx = {"linec": 4, "lineb": 6, "annulus": 2, "hexa": 3, "hexab": 1,
                      "moving": 9, "moving-fast": 0}
    palette = {topo: colorblind[topo_color_idx[topo]] for topo in topologies}
    dark_palette = {topo: tuple(max(0, c - 0.2) for c in mcolors.to_rgb(color))
                    for topo, color in palette.items()}
    topo_labels = {"hexa": "hexa\ncenter", "moving": "mobile", "moving-fast": "mobile\nfast"}
    proxy_artists = [Patch(facecolor=palette[t], edgecolor=palette[t], label=topo_labels.get(t, t), alpha=0.5)
                     for t in topologies]

    rows = []
    for topo in topologies:
        for kappa in kappas:
            if topo == "moving-fast":
                base = _csv_base("moving", kappa, N, tr, 1023, 350)
            else:
                base = _csv_base(topo, kappa, N, tr, tp, rp)
            for trial, df in _runs(base):
                if df.empty:
                    continue
                stab_t = _stabilization_time(df["timestep"].to_numpy(), df["concentration"].to_numpy())
                if topo.startswith("moving"):
                    C = float(np.mean(1 / _final_sizes(df, last_only=False)))
                    eff_msg = np.nan
                else:
                    point = _static_converged_point(df)
                    if point is None:
                        continue
                    C, eff_msg = point
                rows.append({"topo": topo, "kappa": kappa, "trial": trial, "C": C,
                             "effective_msg": eff_msg, "time_s": iter_to_sec(stab_t), "timesteps": stab_t})

    df = pd.DataFrame(rows)
    for topo in topologies:
        sub = df[df["topo"] == topo]
        print(f"{topo}: {len(sub)} runs, per kappa = {sub.groupby('kappa').size().to_dict()}")

    common = dict(x="kappa", hue="topo", order=kappas, hue_order=topologies, palette=palette)

    def violins_and_strips(ax, data, y, topos):
        # one call per topo for its own outline (full hue_order keeps dodge aligned)
        for topo in topos:
            sns.violinplot(data=data[data["topo"] == topo], y=y, **common, dodge=True, saturation=1,
                           density_norm="width", inner="quartile", cut=0, ax=ax, alpha=0.5,
                           linewidth=0.6, linecolor=dark_palette[topo], legend=False)
        sns.stripplot(data=data, y=y, **common, ax=ax, alpha=0.8, jitter=True, dodge=True, size=3, legend=False)

    def dodge_x(topo, kappa):
        """x of a (topo, kappa) violin (seaborn dodge, width 0.8)"""
        n_hue = len(topologies)
        return kappas.index(kappa) + (topologies.index(topo) - (n_hue - 1) / 2) * 0.8 / n_hue

    # final concentration
    violins_and_strips(axC, df, "C", topologies)
    axC.set_xticks(np.arange(len(labels)), labels)
    if has_moving:
        # mobile spreads wider (sizes ~16.5 to ~34)
        axC.set_ylim((0.028, 0.062))
    else:
        axC.set_ylim((1/(N+1.2), 1/(N-1.2)))
    axC.set_title("Final concentration")
    axC.set_xlabel('κ')
    axC.set_ylabel("Concentration")
    axC.grid(True, linestyle='--', alpha=0.5)
    axC.legend(title="Topologies", handles=proxy_artists)
    axC.yaxis.set_major_formatter(plt.ScalarFormatter())
    axC.axhline(1.0/(N-0.5), color="black", ls="--")
    axC.axhline(1.0/(N+0.5), color="black", ls="--")
    axC.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, prune="both"))

    # out-of-range runs -> triangle on the edge + count
    ylo, yhi = axC.get_ylim()
    for (topo, kappa), g in df.groupby(["topo", "kappa"], observed=True):
        x = dodge_x(topo, kappa)
        for sel, y, marker, va in ((g["C"] > yhi, yhi, "^", "top"), (g["C"] < ylo, ylo, "v", "bottom")):
            n_out = int(sel.sum())
            if n_out == 0:
                continue
            axC.plot(x, y, marker=marker, color=dark_palette[topo], ms=4, clip_on=False, zorder=6)
            axC.annotate(f"{n_out}", (x, y), xytext=(3, -2 if va == "top" else 2), textcoords="offset points",
                         ha="left", va=va, fontsize=5, color=dark_palette[topo], annotation_clip=False)

    secay = axC.secondary_yaxis('right', functions=(conc2size, size2conc))
    secay.set_ylabel('Size estimation')
    if has_moving:
        secay.set_yticks([17, N, 22, 26, 32])
    else:
        secay.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, prune="both", integer=True))

    # convergence speed
    dfT = df.dropna(subset=[speed_col])
    topos_T = [t for t in topologies if (dfT["topo"] == t).any()]
    if speed_metric == "effective_msg" and has_moving:
        print("speed_metric='effective_msg': moving runs have no effective_msg, left out of the right panel")
    if scale_kappa:
        for topo in topos_T:
            sns.violinplot(data=dfT[dfT["topo"] == topo], x="kappa", y=speed_col, color=palette[topo], saturation=1,
                           width=1, density_norm="width", cut=0, inner="quartiles", ax=axT, alpha=0.5,
                           native_scale=True, inner_kws={"color": palette[topo]}, linewidth=0.6, edgecolor=dark_palette[topo])
        sns.stripplot(data=dfT, x="kappa", y=speed_col, hue="topo", hue_order=topologies, palette=palette,
                      ax=axT, alpha=0.8, jitter=True, size=3, native_scale=True, legend=False)
    else:
        violins_and_strips(axT, dfT, speed_col, topos_T)
        axT.set_xticks(np.arange(len(labels)), labels)
    axT.set_xlabel('κ')
    axT.set_title("Stabilization time" if speed_metric != "effective_msg" else "Convergence cost")
    axT.grid(True, linestyle='--', alpha=0.5)
    axT.legend(title="Topologies", handles=[p for p, t in zip(proxy_artists, topologies) if t in topos_T])
    axT.set_yscale("log")
    if speed_metric == "effective_msg":
        axT.set_ylabel("Nb updates per agent (avg)")
        if 0.1 in kappas:
            axT.set_yticks([50, 100, 500, 1000, 2000])  # kappas = [0.1 0.2 0.5]
            axT.set_ylim((20, 3000))
        else:
            axT.set_yticks([40, 60, 100, 200, 300])  # kappas = [0.5 0.8]
            axT.set_ylim((20, 400))
    elif speed_metric == "time":
        axT.set_ylabel("Stabilization time (s)")
    else:
        axT.set_ylabel("Stabilization time (timesteps)")
        axT.set_yticks([1000, 2000, 5000, 10000, 20000, 50000])
    axT.yaxis.set_major_formatter(plt.ScalarFormatter())
    axT.yaxis.set_minor_formatter(ticker.NullFormatter())

    suffix = "" if (list(topologies) == ["annulus", "hexa"] and speed_metric == "effective_msg") \
        else "_" + "_".join(topologies) + f"_{speed_metric}"
    fig.savefig(f"figures/plot_kappa_convergence{suffix}.pdf")
    plt.show()


def plot_convergence_static(kappas=[0.1, 0.2, 0.5, 0.8, 0.9], topology="hexa", N=19, mode="wide"):
    """one panel per kappa: 3 on top, 2 below + legend"""
    assert len(kappas) == 5, f"mosaic layout expects exactly 5 kappas, got {len(kappas)}"

    fig = plt.figure(figsize=(TEXT_WIDTH, 2*FIG_HEIGHT), layout="tight")
    gs = fig.add_gridspec(2, 6)
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05)
    rows = [[fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])],
            [fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]]

    kappa_iter = iter(kappas)
    for row in rows:
        for col_idx, ax in enumerate(row):
            _draw_convergence_panel(ax, next(kappa_iter), topology, N, mode,
                                    show_yL=(col_idx == 0), show_yR=(col_idx == len(row) - 1))

    ax_legend = fig.add_subplot(gs[1, 5])
    ax_legend.axis('off')
    ax_legend.legend(*rows[0][0].get_legend_handles_labels(), title="Robot:", loc="center")

    fig.suptitle(f"N = {N}, {topology}")
    plt.show()
    fig.savefig(f"figures/supmat_plot_static_{topology}.pdf")


def plot_convergence_dynamic_pooled(kappa=0.1, N=19, tr=0.01, tp=1023, rp=350, limited=True, n_trials=10,
                                    bin_width=600, min_samples=4):
    """pooled mobile panel alone (half width)"""
    fig, ax = plt.subplots(1, 1, figsize=(TEXT_WIDTH/2, FIG_HEIGHT), layout="tight")
    fig.suptitle(f"N = {N}, mobile, κ = {kappa}")

    n_loaded, steps, centers, edges = _draw_pooled_panel(
        ax, kappa, N, tr, tp, rp, limited, n_trials, bin_width, min_samples)
    _apply_common_xaxis(ax, ax.get_xlim()[1])
    ax.set_xlabel("Time (s)")

    plt.show()
    fig.savefig(f"figures/fig_moving_N{N}_kappa{kappa}_pooled.pdf")
    print(f"{n_loaded} runs pooled, {len(steps)} samples, "
          f"{len(centers)}/{len(edges)-1} bins kept")
    return fig


def plot_convergence_combined(kappa=0.1, N=19, tr=0.01, tp=256, rp=256, mode="wide_insert", limited=False,
                              n_trials=10, bin_width=600, min_samples=4):
    """annulus, hexa, mobile convergence in one row + stabilization times"""
    fig, (annulus_ax, hexa_ax, mobile_ax) = plt.subplots(1, 3, figsize=(TEXT_WIDTH, FIG_HEIGHT) if kappa==0.5 else (TEXT_WIDTH, 2), layout="tight")
    fig.get_layout_engine().set(pad=0.5, w_pad=0.6, h_pad=0.05)

    # shared y-scale: conc. label on the left panel, size on the right one
    _draw_convergence_panel(annulus_ax, kappa, "annulus", N, mode, show_yL=True, show_yR=False)
    _draw_convergence_panel(hexa_ax, kappa, "hexa", N, mode, show_yL=False, show_yR=False)
    annulus_ax.set_title("annulus")
    hexa_ax.set_title("hexa")
    for ax in (annulus_ax, hexa_ax):
        # below the inset
        ax.legend(title="Robot:", loc="upper right", bbox_to_anchor=(1.0, 0.46),
                  title_fontsize=BASE_FONT_SIZE,
                  handletextpad=0.2, labelspacing=0.3, borderpad=0.3)

    # kappa=0.9: median ~24-26, out of the default inset
    mobile_inset_sizes = {0.9: [17, 19, 22, 25, 28]}.get(kappa)
    _draw_pooled_panel(mobile_ax, kappa, N, tr, tp, rp, limited, n_trials, bin_width, min_samples,
                       show_yL=False, show_yR=True, inset_sizes=mobile_inset_sizes)
    mobile_ax.set_title("mobile")

    # each x-axis stops at its own last sample
    for ax in (hexa_ax, annulus_ax, mobile_ax):
        _apply_common_xaxis(ax, ax.dataLim.x1)

    for ax, topo in ((hexa_ax, "hexa"), (annulus_ax, "annulus"), (mobile_ax, "moving")):
        times = _stabilization_times(_csv_base(topo, kappa, N, tr, tp, rp), n_trials)
        print(f"{ax.get_title()}: stabilization times (timesteps) = {times}")
        _mark_stabilization(ax, times)

    fig.suptitle(f"N = {N}, κ = {kappa}")
    plt.show()
    if kappa==0.5:
        fig.savefig(f"figures/plot_pogobots_convergence_kappa{kappa}.pdf")
    else:
        fig.savefig(f"figures/supmat_plot_pogobots_convergence_kappa{kappa}.pdf")
    return fig


def plot_correct_runs_table(kappas=(0.1, 0.2, 0.5, 0.8, 0.9), N=19, tr=0.01, tp=256, rp=256, n_trials=10, extended=False):
    """nb of runs where all robots end on N, per topo & kappa ("correct/available")"""
    # (label, topo, tp, rp, tmax)
    series = [("annulus", "annulus", tp, rp, None),
              ("hexa", "hexa", tp, rp, None),
              ("mobile", "moving", tp, rp, None)]
    if extended:
        series.insert(2, ("com-fast (hexa)", "hexa", tp, rp, 15))
        series.append(("mobile-fast", "moving", 1023, 350, None))
    cmap = mcolors.LinearSegmentedColormap.from_list("rg", ["#f4c7c3", "#fff2cc", "#c9e7c4"])

    cells, colors = [], []
    for label, topo, s_tp, s_rp, s_tmax in series:
        row, row_colors = [], []
        for kappa in kappas:
            ok, total = 0, 0
            for _, df in _runs(_csv_base(topo, kappa, N, tr, s_tp, s_rp, s_tmax), n_trials):
                total += 1
                ok += bool(np.all(np.round(_final_sizes(df, last_only=(topo != "moving"))) == N))
            if total == 0:
                row.append("–")
                row_colors.append("white")
            else:
                row.append(f"{ok}/{total}")
                row_colors.append(cmap(ok / total))
                print(f"{label} kappa={kappa}: {ok}/{total} runs correct")
        cells.append(row)
        colors.append(row_colors)

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * 0.45, 0.85 * (len(series) + 1) / 4))
    ax.axis("off")
    table = ax.table(cellText=cells, cellColours=colors,
                     rowLabels=[s[0] for s in series], colLabels=[f"κ = {k}" for k in kappas],
                     cellLoc="center", rowLoc="center",
                     bbox=[0.12, 0.0, 0.88, 0.8])  # room for title
    table.auto_set_font_size(False)
    table.set_fontsize(BASE_FONT_SIZE)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("0.6")
        cell.set_linewidth(0.5)
        if r == 0 or c == -1:
            cell.set_text_props(weight="bold")
    ax.set_title(f"Runs converging to N = {N}", fontsize=BASE_FONT_SIZE, pad=0, y=0.88)
    fig.tight_layout(pad=0.2)
    plt.show()
    filename = "table_correct_runs" + ("_extended" if extended else "")
    fig.savefig(f"figures/{filename}.pdf", bbox_inches="tight")
    return fig


if __name__ == "__main__":
    # plot_scatter_plots(kappas=[0.1, 0.2, 0.5, 0.8, 0.9], topologies=["annulus", "hexa"])
    # plot_scatter_plots(kappas=[0.1, 0.2, 0.5, 0.8, 0.9], topologies=["annulus", "hexa", "moving"])
    # plot_scatter_plots(kappas=[0.1, 0.2, 0.5, 0.8, 0.9], topologies=["annulus", "hexa", "moving"], speed_metric="timesteps")
    # plot_scatter_plots(kappas=[0.1, 0.2, 0.5, 0.8, 0.9], topologies=["annulus", "hexa", "moving", "moving-fast"])

    # plot_convergence_dynamic_pooled(kappa=0.1)
    # plot_convergence_dynamic_pooled(kappa=0.5)

    # for kappa in (0.1, 0.2, 0.5, 0.8, 0.9):
    #     plot_convergence_combined(kappa=kappa)

    plot_correct_runs_table()
    plot_correct_runs_table(extended=True)

    ##### SUPMAT :
    # for topology in ("hexa", "annulus"):
    #     for mode in ("wide_insert", "wide", "zoomed"):
    #         plot_convergence_static(topology=topology, mode=mode)

    pass
