import math
import os
import re
import json
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import colorsys
import glob
import matplotlib.ticker as ticker
import seaborn as sns
from itertools import product
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from sklearn.metrics import median_absolute_error
from scipy.stats import mannwhitneyu
import pyarrow as pa
import pyarrow.feather as feather

import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)


np.set_printoptions(threshold=sys.maxsize)
pd.set_option('display.max_rows', None)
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

# annot sizes, rel. to BASE_FONT_SIZE
ANNOT_MAIN = BASE_FONT_SIZE * 0.7  # bold value (kappa*)
ANNOT_SUB = ANNOT_MAIN * 0.7  # 2nd line
ANNOT_PCT = ANNOT_MAIN * 2/3  # % missing
ANNOT_EMPH = ANNOT_MAIN * 1.5  # emph
ANNOT_EMPH_SUB = ANNOT_EMPH * 0.7  # emph 2nd line
plt.style.use('seaborn-v0_8-colorblind') 


# @lru_cache(maxsize=20)
def load_feather(filepath, slice=False, N=169, usecols=None):
    feather_path = f"{filepath}_seed.feather" if seed else f"{filepath}.feather"
    table = feather.read_table(feather_path, columns=usecols, memory_map=True)
    if slice:
        table = table.slice(len(table)-N, N)
    df = table.to_pandas()
    return df


max_int_size, min_int_size = np.iinfo(int).max, np.iinfo(int).min

seed = sys.argv[1].lower() == "true" if len(sys.argv) > 1 else False

# print(sys.argv)
# print(seed)


def iter_to_sec(x):
    return x / 60

def sec_to_iter(x):
    return x * 60


def conc2size(x):
    return 1/x

def size2conc(x):
    return 1.0/x


topologies = ["line", "annulus", "hexa-paving"] 
spot_positions = ["border", "center"]
product_topo_pos = list(product(topologies, spot_positions))
product_topo_pos.remove(("annulus","border"))

def get_topo_config(supmat_topo=False):
    """all 5 (topo, pos) if supmat, else the 3 of the main text"""
    cfg = product_topo_pos.copy()
    if not supmat_topo:
        cfg.remove(("line","border"))
        cfg.remove(("line","center"))
        cfg.remove(("hexa-paving","border"))
    return cfg

algos = ["ADA", "PS"]
ALGO_DISPLAY = {"PS": "PS-κ"}  # display only
global_kappas = [0.1, 0.2, 0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
Ns = [7, 19, 37, 61, 91, 127, 169]
p_losses = [0.0, 0.1, 0.2, 0.5]
rhos = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5, 0.6, 0.7, 0.8]
# speeds = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
speeds = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
tr = 0.1

# Overleaf: textwidth 7in, textheight 9in, columnwidth ~3.3in -> figsize = real size
TEXT_WIDTH = 7.0  # figure*
MIN_FIG_HEIGHT = 2.5
MAX_HEIGHT = 9.0  # textheight

# idx in colorblind palette, same as topo_color_idx in read_csv.py (blues = mobile)
TOPO_COLOR_IDX = {
    ("line", "center"): 4,         # reddish purple
    ("line", "border"): 6,         # pink
    ("annulus", "center"): 2,      # green
    ("hexa-paving", "center"): 3,  # vermilion
    ("hexa-paving", "border"): 1,  # orange
}

def topo_colors(topo_config):
    colorblind = sns.color_palette("colorblind", n_colors=10)
    return [colorblind[TOPO_COLOR_IDX[(topo,pos)]] for (topo,pos) in product_topo_pos if (topo,pos) in topo_config]

def rho_colors(n):
    """n blues for mobile runs (one per rho)"""
    colorblind = sns.color_palette("colorblind", n_colors=10)
    return sns.blend_palette([colorblind[9], colorblind[0], "#0b2545"], n_colors=n)

def get_palette(topo_config):
    """colors per (topo, pos) in topo_config, then one per rho"""
    return topo_colors(topo_config)+rho_colors(len(rhos))



def _load_last_step(fname, n, trial):
    """trial = on-disk nb (from 1)"""
    try:
        df = load_feather(f"{fname}_{trial}", slice=True, N=n, usecols=("step", "id", "C", "#msg_utiles"))
    except Exception as e:
        return e
    if len(df) == 0:
        return df
    converged_timestep = int(df["step"].max())
    return df[df["step"] == converged_timestep]


_STATIC_FILENAME_RE = re.compile(
    r'^(?P<topo>[a-zA-Z-]+)_(?P<N>\d+)_(?P<kappa>[\d.]+)_(?P<pos>[a-z]+)_pl(?P<pl>[\d.]+)_(?P<trial>\d+)(?P<seed>_seed)?\.feather$'
)
_MOBILE_FILENAME_RE = re.compile(
    r'^mobile_(?P<N>\d+)_(?P<kappa>[\d.]+)_center_rho(?P<rho>[\d.]+)_s(?P<speed>[\d.]+)_tr(?P<tr>[\d.]+)_pl(?P<pl>[\d.]+)_(?P<trial>\d+)(?P<seed>_seed)?\.feather$'
)


def _index_static_dir(algo, topo):
    """(N, kappa, pos, p_loss) -> sorted trials (one listdir instead of glob)"""
    index = {}
    dirpath = f"{algo}/feather/{topo}"
    try:
        entries = os.listdir(dirpath)
    except FileNotFoundError:
        return index

    for name in entries:
        m = _STATIC_FILENAME_RE.match(name)
        if not m or m.group("topo") != topo or bool(m.group("seed")) != seed:
            continue
        key = (m.group("N"), m.group("kappa"), m.group("pos"), m.group("pl"))
        index.setdefault(key, []).append(int(m.group("trial")))

    for key in index:
        index[key].sort()
    return index


def _index_mobile_dir(algo):
    """idem for mobile/: (N, kappa, rho, speed, tr, p_loss) -> sorted trials"""
    index = {}
    dirpath = f"{algo}/feather/mobile"
    try:
        entries = os.listdir(dirpath)
    except FileNotFoundError:
        return index

    for name in entries:
        m = _MOBILE_FILENAME_RE.match(name)
        if not m or bool(m.group("seed")) != seed:
            continue
        key = (m.group("N"), m.group("kappa"), m.group("rho"), m.group("speed"), m.group("tr"), m.group("pl"))
        index.setdefault(key, []).append(int(m.group("trial")))

    for key in index:
        index[key].sort()
    return index


CONVERGENCE_FILE = "all_data_convergence.feather"
MANIFEST_FILE = "all_data_convergence.manifest.feather"
_LEGACY_MANIFEST_FILE = "all_data_convergence.manifest.json"
_convergence_df_cache = None

def load_convergence_df(force_reload=False):
    """cached load of all_data_convergence.feather"""
    global _convergence_df_cache
    if _convergence_df_cache is None or force_reload:
        _convergence_df_cache = feather.read_table(CONVERGENCE_FILE).to_pandas()
    return _convergence_df_cache


def _load_manifest():
    """filepath -> mtime at last read (feather rather than json, too big)"""
    if os.path.exists(MANIFEST_FILE):
        table = feather.read_table(MANIFEST_FILE)
        return dict(zip(table.column("filepath").to_pylist(), table.column("mtime").to_pylist()))

    if os.path.exists(_LEGACY_MANIFEST_FILE):
        with open(_LEGACY_MANIFEST_FILE) as f:
            manifest = json.load(f)
        _save_manifest(manifest)
        os.remove(_LEGACY_MANIFEST_FILE)
        return manifest

    return {}


def _save_manifest(manifest):
    table = pa.table({"filepath": list(manifest.keys()), "mtime": list(manifest.values())})
    feather.write_feather(table, MANIFEST_FILE, compression="zstd")


def convergence_matrices_from_csv(df_selection, N, nb_trials=50, label=None, verbose=True):
    """(nb_trials, N) concentrations/updates matrices from filtered convergence rows
    -> (all_concentrations, all_exchanges, nb_runs). label: prints MISSING if < nb_trials"""
    all_concentrations = np.full((nb_trials, N), np.nan, dtype=float)
    all_exchanges = np.full((nb_trials, N), np.nan, dtype=float)
    nb_runs = 0

    trials = sorted(df_selection["trial"].unique())
    for trial in trials[:nb_trials]:
        df_trial = df_selection[df_selection["trial"] == trial].sort_values("id")
        if len(df_trial) != N:
            continue

        conc = df_trial["C"].to_numpy()
        estimates = np.round(1 / conc).astype(int)
        if np.any(estimates != estimates[0]) or np.all(estimates == max_int_size) or np.all(estimates == min_int_size):
            conc = np.zeros_like(conc)

        all_concentrations[nb_runs] = conc
        all_exchanges[nb_runs] = df_trial["nb_updates"].to_numpy()
        nb_runs += 1

    if verbose and label is not None and nb_runs < nb_trials:
        if nb_runs == 0:
            print(f"- MISSING: {label} (0/{nb_trials} trials)")
        else:
            print(f"- INCOMPLETE: {label} ({nb_runs}/{nb_trials} trials)")

    return all_concentrations, all_exchanges, nb_runs


def get_all_convergence_data(algos=algos, Ns=Ns, kappas=global_kappas, p_losses=p_losses, rhos=rhos, speeds=speeds, tr=tr, verbose=True, incremental=True):
    """rebuilds all_data_convergence.feather for the given scope (all trials on disk, no nb_trials cap)
    incremental: files w/ unchanged mtime aren't reread"""
    all_data = []
    reused_dfs = []

    # one listdir per dir (glob too slow w/ lots of files)
    static_indices = {}
    for algo in algos:
        for (topo, _pos) in product_topo_pos:
            if (algo, topo) not in static_indices:
                static_indices[(algo, topo)] = _index_static_dir(algo, topo)

    mobile_indices = {algo: _index_mobile_dir(algo) for algo in algos}

    manifest = _load_manifest() if incremental else {}
    new_manifest_entries = {}

    old_df = None
    old_static_groups = {}
    old_mobile_groups = {}
    if incremental and os.path.exists(CONVERGENCE_FILE):
        old_df = feather.read_table(CONVERGENCE_FILE).to_pandas()
        old_static = old_df[old_df["topo"] != "mobile"]
        old_static_groups = old_static.groupby(["algo", "N", "kappa", "p_loss", "topo", "pos", "trial"], sort=False).groups
        old_mobile = old_df[old_df["topo"] == "mobile"]
        old_mobile_groups = old_mobile.groupby(["algo", "N", "kappa", "p_loss", "rho", "speed", "tr", "trial"], sort=False).groups

    def _seeded_path(filename, trial):
        return f"{filename}_{trial}_seed.feather" if seed else f"{filename}_{trial}.feather"

    # static: topo/pos
    for algo in algos:
        for N in Ns:
            for kappa in kappas:
                for p_loss in p_losses:
                    for (topo, pos) in product_topo_pos:
                        key = (f"{N}", f"{kappa}", pos, f"{p_loss}")
                        trials_available = static_indices[(algo, topo)].get(key, [])
                        filename = f"{algo}/feather/{topo}/{topo}_{N}_{kappa}_{pos}_pl{p_loss}"

                        if not trials_available:
                            continue

                        trials_to_read = []
                        for trial_num in trials_available:
                            filepath = _seeded_path(filename, trial_num)
                            try:
                                mtime = os.path.getmtime(filepath)
                            except OSError:
                                mtime = None
                            new_manifest_entries[filepath] = mtime

                            group_key = (algo, N, kappa, p_loss, topo, pos, trial_num)
                            if mtime is not None and manifest.get(filepath) == mtime and group_key in old_static_groups:
                                reused_dfs.append(old_df.loc[old_static_groups[group_key]])
                            else:
                                trials_to_read.append(trial_num)

                        if not trials_to_read:
                            continue

                        with ThreadPoolExecutor(max_workers=8) as ex:
                            dfs = list(ex.map(lambda t: _load_last_step(filename, N, t), trials_to_read))

                        for trial_num, df_last_step in zip(trials_to_read, dfs):
                            if isinstance(df_last_step, Exception) or len(df_last_step) == 0:
                                continue

                            n_rows = len(df_last_step)
                            all_data.append({
                                "algo": np.full(n_rows, algo),
                                "N": np.full(n_rows, N, dtype=np.int32),
                                "kappa": np.full(n_rows, kappa),
                                "p_loss": np.full(n_rows, p_loss),
                                "topo": np.full(n_rows, topo),
                                "pos": np.full(n_rows, pos, dtype=object),
                                "rho": np.full(n_rows, np.nan, dtype=float),
                                "speed": np.full(n_rows, np.nan, dtype=float),
                                "tr": np.full(n_rows, np.nan, dtype=float),
                                "trial": np.full(n_rows, trial_num, dtype=np.int32),
                                "step": df_last_step["step"].to_numpy(),
                                "id": df_last_step["id"].to_numpy(),
                                "C": df_last_step["C"].to_numpy(),
                                "nb_updates": df_last_step["#msg_utiles"].to_numpy(),
                            })

    # mobile: rho/speed/tr
    for algo in algos:
        for N in Ns:
            for kappa in kappas:
                for p_loss in p_losses:
                    for rho in rhos:
                        for speed in speeds:
                            key = (f"{N}", f"{kappa}", f"{rho}", f"{speed}", f"{tr}", f"{p_loss}")
                            trials_available = mobile_indices[algo].get(key, [])
                            filename = f"{algo}/feather/mobile/mobile_{N}_{kappa}_center_rho{rho}_s{speed}_tr{tr}_pl{p_loss}"

                            if not trials_available:
                                continue

                            trials_to_read = []
                            for trial_num in trials_available:
                                filepath = _seeded_path(filename, trial_num)
                                try:
                                    mtime = os.path.getmtime(filepath)
                                except OSError:
                                    mtime = None
                                new_manifest_entries[filepath] = mtime

                                group_key = (algo, N, kappa, p_loss, rho, speed, tr, trial_num)
                                if mtime is not None and manifest.get(filepath) == mtime and group_key in old_mobile_groups:
                                    reused_dfs.append(old_df.loc[old_mobile_groups[group_key]])
                                else:
                                    trials_to_read.append(trial_num)

                            if not trials_to_read:
                                continue

                            with ThreadPoolExecutor(max_workers=8) as ex:
                                dfs = list(ex.map(lambda t: _load_last_step(filename, N, t), trials_to_read))

                            for trial_num, df_last_step in zip(trials_to_read, dfs):
                                if isinstance(df_last_step, Exception) or len(df_last_step) == 0:
                                    continue

                                n_rows = len(df_last_step)
                                all_data.append({
                                    "algo": np.full(n_rows, algo),
                                    "N": np.full(n_rows, N, dtype=np.int32),
                                    "kappa": np.full(n_rows, kappa),
                                    "p_loss": np.full(n_rows, p_loss),
                                    "topo": np.full(n_rows, "mobile"),
                                    "pos": np.full(n_rows, None, dtype=object),
                                    "rho": np.full(n_rows, rho),
                                    "speed": np.full(n_rows, speed),
                                    "tr": np.full(n_rows, tr),
                                    "trial": np.full(n_rows, trial_num, dtype=np.int32),
                                    "step": df_last_step["step"].to_numpy(),
                                    "id": df_last_step["id"].to_numpy(),
                                    "C": df_last_step["C"].to_numpy(),
                                    "nb_updates": df_last_step["#msg_utiles"].to_numpy(),
                                })

    pieces = []

    if old_df is not None:
        inside_static = ((old_df["topo"] != "mobile") & old_df["algo"].isin(algos) & old_df["N"].isin(Ns) &
                          old_df["kappa"].isin(kappas) & old_df["p_loss"].isin(p_losses))
        inside_mobile = ((old_df["topo"] == "mobile") & old_df["algo"].isin(algos) & old_df["N"].isin(Ns) &
                          old_df["kappa"].isin(kappas) & old_df["p_loss"].isin(p_losses) &
                          old_df["rho"].isin(rhos) & old_df["speed"].isin(speeds) & (old_df["tr"] == tr))
        outside_df = old_df[~(inside_static | inside_mobile)]
        if len(outside_df) > 0:
            pieces.append(outside_df)

    if reused_dfs:
        pieces.append(pd.concat(reused_dfs, ignore_index=True))

    if all_data:
        pieces.append(pd.DataFrame({
            "algo": np.concatenate([d["algo"] for d in all_data]),
            "N": np.concatenate([d["N"] for d in all_data]),
            "kappa": np.concatenate([d["kappa"] for d in all_data]),
            "p_loss": np.concatenate([d["p_loss"] for d in all_data]),
            "topo": np.concatenate([d["topo"] for d in all_data]),
            "pos": np.concatenate([d["pos"] for d in all_data]),
            "rho": np.concatenate([d["rho"] for d in all_data]),
            "speed": np.concatenate([d["speed"] for d in all_data]),
            "tr": np.concatenate([d["tr"] for d in all_data]),
            "trial": np.concatenate([d["trial"] for d in all_data]),
            "step": np.concatenate([d["step"] for d in all_data]),
            "id": np.concatenate([d["id"] for d in all_data]),
            "C": np.concatenate([d["C"] for d in all_data]),
            "nb_updates": np.concatenate([d["nb_updates"] for d in all_data])
        }))

    if not pieces:
        print("No convergence data found.")
        return

    df = pd.concat(pieces, ignore_index=True) if len(pieces) > 1 else pieces[0]

    table = pa.Table.from_pandas(df, preserve_index=False)
    feather.write_feather(table, CONVERGENCE_FILE, compression="zstd")
    del df

    if incremental:
        manifest.update(new_manifest_entries)
        _save_manifest(manifest)

    global _convergence_df_cache
    _convergence_df_cache = None

    if verbose:
        print(f"{len(reused_dfs)} trial(s) reused from cache, {len(all_data)} trial(s) (re)read from disk.")


def list_missing_runs(algo="PS", Ns=Ns, kappas=global_kappas, p_losses=p_losses, rhos=rhos, speeds=speeds, tr=tr,
                       nb_trials=None, static_nb_trials=50, mobile_nb_trials=50,
                       static_skip_untouched=True, mobile_skip_untouched=True,
                       mobile_sweep_lines_only=False, mobile_default_rho=0.3, mobile_default_speed=2.0):
    """missing trials of algo (scans feather dirs, not the cache), split static/mobile
    *_nb_trials = floor, target = max(floor, max trial reached for (N, kappa, p_loss))
    *_skip_untouched: skip combos w/ 0 trials (never launched)
    mobile_sweep_lines_only: only (rho, default speed) & (default rho, speed), not the full grid"""
    if nb_trials is not None:
        static_nb_trials = mobile_nb_trials = nb_trials


    static_indices = {}
    for (topo, _pos) in product_topo_pos:
        if topo not in static_indices:
            static_indices[topo] = _index_static_dir(algo, topo)
    mobile_index = _index_mobile_dir(algo)

    # (N, kappa, p_loss) -> max trial seen (detects extended xps)
    static_max_trial = {}
    for topo_index in static_indices.values():
        for (n, kappa, _pos, pl), trials in topo_index.items():
            combo = (n, kappa, pl)
            static_max_trial[combo] = max(static_max_trial.get(combo, 0), max(trials))

    mobile_max_trial = {}
    for (n, kappa, _rho, _speed, _tr, pl), trials in mobile_index.items():
        combo = (n, kappa, pl)
        mobile_max_trial[combo] = max(mobile_max_trial.get(combo, 0), max(trials))

    static_missing = []
    for N in Ns:
        for kappa in kappas:
            for p_loss in p_losses:
                target = max(static_nb_trials, static_max_trial.get((f"{N}", f"{kappa}", f"{p_loss}"), 0))
                for (topo, pos) in product_topo_pos:
                    key = (f"{N}", f"{kappa}", pos, f"{p_loss}")
                    present = set(static_indices[topo].get(key, []))
                    if static_skip_untouched and not present:
                        continue
                    for trial in range(1, target + 1):
                        if trial not in present:
                            static_missing.append({"topo": topo, "pos": pos, "N": N, "kappa": kappa,
                                                    "p_loss": p_loss, "trial": trial})

    if mobile_sweep_lines_only:
        rho_speed_pairs = sorted({(rho, mobile_default_speed) for rho in rhos} |
                                  {(mobile_default_rho, speed) for speed in speeds})
    else:
        rho_speed_pairs = [(rho, speed) for rho in rhos for speed in speeds]

    mobile_missing = []
    for N in Ns:
        for kappa in kappas:
            for p_loss in p_losses:
                target = max(mobile_nb_trials, mobile_max_trial.get((f"{N}", f"{kappa}", f"{p_loss}"), 0))
                for rho, speed in rho_speed_pairs:
                    key = (f"{N}", f"{kappa}", f"{rho}", f"{speed}", f"{tr}", f"{p_loss}")
                    present = set(mobile_index.get(key, []))
                    if mobile_skip_untouched and not present:
                        continue
                    for trial in range(1, target + 1):
                        if trial not in present:
                            mobile_missing.append({"N": N, "kappa": kappa, "p_loss": p_loss, "rho": rho,
                                                    "speed": speed, "tr": tr, "trial": trial})

    print(f"{algo}: {len(static_missing)} missing static trial(s) (floor {static_nb_trials}), "
          f"{len(mobile_missing)} missing mobile trial(s) (floor {mobile_nb_trials}) "
          f"(scope: {len(Ns)} Ns x {len(kappas)} kappas x {len(p_losses)} p_losses x "
          f"({len(product_topo_pos)} static combos + {len(rho_speed_pairs)} rho/speed combos)).")

    return static_missing, mobile_missing


_SIMU_SCRIPT_BY_ALGO = {"ADA": "simu_ada.py", "PS": "simu_ps.py"}


def write_missing_runs_script(algo="ADA", output_path=None, stop_at_timestep=0,
                               placeholder_rho=0.05, placeholder_speed=2.0, placeholder_tr=0.1, move_every_k=1,
                               include_static=True, include_mobile=True,
                               **list_missing_runs_kwargs):
    """writes {algo}/run_missing.sh, one line per missing trial (same CLI -> same seed/filename)
    scope: include_static/include_mobile, Ns=, kappas=... (-> list_missing_runs)
    placeholder_rho/speed/tr: static only (unused)
    usage: cd PS && bash run_missing.sh"""
    static_missing, mobile_missing = list_missing_runs(algo=algo, **list_missing_runs_kwargs)
    if not include_static:
        static_missing = []
    if not include_mobile:
        mobile_missing = []

    script_name = _SIMU_SCRIPT_BY_ALGO[algo]

    def _command(topology, N, kappa, pos, p_loss, trial, rho, speed, tr):
        args = [trial, topology, N, kappa, pos, p_loss, stop_at_timestep, rho, speed, move_every_k, tr, seed, False, False]
        return f"python3 {script_name} " + " ".join(str(a) for a in args)

    lines = ["#!/bin/bash",
             f"# Auto-generated by write_missing_runs_script('{algo}') -- run with this directory as cwd.",
             ""]

    for run in static_missing:
        lines.append(_command(run["topo"], run["N"], run["kappa"], run["pos"], run["p_loss"], run["trial"],
                               placeholder_rho, placeholder_speed, placeholder_tr))

    for run in mobile_missing:
        lines.append(_command("mobile", run["N"], run["kappa"], "center", run["p_loss"], run["trial"],
                               run["rho"], run["speed"], run["tr"]))

    if output_path is None:
        output_path = f"{algo}/run_missing.sh"

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {len(static_missing) + len(mobile_missing)} command(s) to {output_path}")
    return output_path



def figpath(name, supmat_topo=False):
    """figures/ prefix (+ supmat_ if supmat_topo)"""
    return f"figures/{'supmat_' if supmat_topo else ''}{name}"


def lighten_color(color, amount=0.5):
    """Éclaircit une couleur RGB d'un certain facteur (0 = noir, 1 = inchangé)."""
    import colorsys
    try:
        c = mcolors.to_rgb(color)
    except ValueError:
        c = mcolors.to_rgb(mcolors.to_hex(color))
    h, l, s = colorsys.rgb_to_hls(*c)
    l = max(0, min(1, l * amount))
    return colorsys.hls_to_rgb(h, l, s)

def desaturate_color(color, saturation_factor=0.3):
    """Désature une couleur en réduisant sa saturation."""
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    s = s * saturation_factor  # Réduit la saturation
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return (r, g, b)

# x in timesteps (60/s), ticks in s (cf read_csv.py)
_XTICK_STEPS_S = [1, 2, 2.5, 3, 5, 10, 20, 25, 50, 100]
_XFMT = ticker.FuncFormatter(lambda x, _: f"{iter_to_sec(x):g}")

def _set_seconds_xaxis(ax, xmax, max_intervals=5):
    """xlim 0..xmax (steps), ticks at round secs (<= max_intervals)"""
    xmax_s = iter_to_sec(xmax)
    step = next((st for st in _XTICK_STEPS_S if np.ceil(xmax_s / st) <= max_intervals), _XTICK_STEPS_S[-1])
    ax.set_xlim(left=0, right=xmax)
    ax.set_xticks(sec_to_iter(np.arange(0, xmax_s + 1e-9, step)))
    ax.xaxis.set_major_formatter(_XFMT)

def _mark_stabilization(ax, times, on_top=False, in_steps=False):
    """median stabilization time (dotted line) + IQR band + median label, cf read_csv.py
    on_top: band over curves. in_steps: label in steps"""
    times = times[~np.isnan(times)]
    if times.size == 0:
        return
    q25, q50, q75 = np.percentile(times, [25, 50, 75])
    if on_top:
        ax.axvspan(q25, q75, color="0.3", alpha=0.3, linewidth=0, zorder=4)
    else:
        ax.axvspan(q25, q75, color="0.3", alpha=0.12, linewidth=0, zorder=0)
    ax.axvline(q50, color="0.2", ls=":", lw=1.0, zorder=5)
    label = f"{q50:.0f}" if in_steps else f"{iter_to_sec(q50):.1f} s"
    ax.text(q50, 0.92, label, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=BASE_FONT_SIZE, color="0.2", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

def plot_static_convergence(algo="ADA", N=19, kappa=0.5, p_loss=0.0, stop_timestep=850, nb_trials=50, supmat_topo=False):

    topo_config = get_topo_config(supmat_topo)
    palette = get_palette(topo_config)

    fig, axs = plt.subplots(1,len(topo_config),figsize=(TEXT_WIDTH,MIN_FIG_HEIGHT),sharey=True,constrained_layout=True)

    for i, (topo, pos) in enumerate(topo_config):
        if topo == "annulus":
            topo_label = "annulus"  
        elif topo == "hexa-paving":
            topo_label = f"hexa-{pos}"
        else :
            topo_label = f"{topo}-{pos}"
        color = palette[i]

        filename = f"{algo}/feather/{topo}/{topo}_{N}_{kappa}_{pos}_pl{p_loss}"
        filename += f"_stop{stop_timestep}" if stop_timestep else ""
        files = glob.glob(filename+"*")
        if len(files) == 0:
            print(f"- MISSING files: {filename}_x.feather")
            continue
        
        convergence_step = 0
        stab_times = []
        concentrations = []
        for trial in range(1,nb_trials+1):
            try:
                df = load_feather(f"{filename}_{trial}", slice=False, N=N, usecols=("step","id","C"))
            except:
                print(f"- MISSING file: {filename}_{trial}.feather")
                break

            convergence_step_trial = 0
            stab_time_trial = np.nan  # stays NaN if the run is not in consensus at its last step
            for t, group in df.iloc[::-1].groupby("step", sort=False):
                values = group["C"].to_numpy()
                estimates = np.round(1 / values).astype(int)
                if np.all(estimates == estimates[0]):
                    convergence_step_trial = t
                    stab_time_trial = t
                else:
                    break
            stab_times.append(stab_time_trial)

            if convergence_step_trial > convergence_step:
                convergence_step = convergence_step_trial

            robot_ids = np.unique(df[["id"]])
            for robot_id in robot_ids:
                df_robot = df[df["id"] == robot_id].sort_values("step")
                if not stop_timestep:
                    axs[i].plot(df_robot["step"].values, df_robot["C"].values, color=color, alpha=0.2, rasterized=True)
                if stop_timestep:
                    series = df_robot["C"].to_numpy()
                    padded = np.full(stop_timestep, np.nan)
                    padded[:min(len(series), stop_timestep)] = series[:stop_timestep]
                    concentrations.append(padded)

        concentrations = np.array(concentrations)
        # print(concentrations)
        if stop_timestep:
            convergence_step = min(convergence_step, stop_timestep)
            concentrations = np.array(concentrations).T
            axs[i].plot(np.arange(stop_timestep), concentrations, color=color, alpha=0.3, rasterized=True)
            
        axs[i].grid(True, linestyle='--', alpha=0.5, axis='y')  # horizontal only, as in read_csv.py
        axs[i].set_title(topo_label)

        rlim = stop_timestep if stop_timestep else convergence_step
        _set_seconds_xaxis(axs[i], rlim)
        # concentration ticks at sizes N-2..N+1, as in read_csv.py's zoomed panels
        yticks = [1/(N-2), 1/(N-1), 1/N, 1/(N+1)]
        axs[i].set_yticks(yticks, [f"{yt:.3f}" for yt in yticks])
        axs[i].set_ylim(bottom=1/(N+1.5), top=1/(N-2.5))

        axs[i].axhline(1.0/(N-0.5), color="black", ls="--")
        axs[i].axhline(1.0/(N+0.5), color="black", ls="--")

        if (topo, pos) == ("line", "border"):
            axs[i].set_ylabel("Concentration")
        if i > 0:
            axs[i].tick_params(axis='y', which='both', left=False, labelleft=False)

        if topo == "annulus":
            axs[i].set_xlabel("Time (s)")

        if (topo, pos) == ("hexa-paving","center"):
            secay = axs[i].secondary_yaxis('right', functions=(conc2size, size2conc))
            secay.set_ylabel('Size estimation')
            # secay.set_yticks([1,2,3,5,19])
            secay.set_yticks([17,18,19,20])

        stab_times = np.asarray(stab_times, dtype=float)
        print(f"{axs[i].get_title()}: stabilization times (timesteps) = {stab_times}")
        _mark_stabilization(axs[i], stab_times, on_top=True)


    fig.suptitle(f"N = {N}, κ = {kappa}")
    fig.savefig(figpath(f"plot_static_convergence_kappa{kappa}_N{N}_ploss{p_loss}_{algo}.pdf", supmat_topo))
    plt.show()

def plot_mobile_convergence(algo="ADA", N=19, kappa=0.5, p_loss=0.0, speed=2.0, tr=tr, stop_timestep=400, nb_trials=50, supmat_topo=False):

    topo_config = get_topo_config(supmat_topo)
    this_rhos = [0.05, 0.35, 0.8]
    palette = topo_colors(topo_config)+rho_colors(len(this_rhos))

    fig, axs = plt.subplots(1,len(this_rhos),figsize=(TEXT_WIDTH,MIN_FIG_HEIGHT),sharey=True,constrained_layout=True)

    for i, rho in enumerate(this_rhos):
        color = palette[-3+i]

        filename = f"{algo}/feather/mobile/mobile_{N}_{kappa}_center_rho{rho}_s{speed}_tr{tr}_pl{p_loss}"
        filename += f"_stop{stop_timestep}" if stop_timestep else ""
        files = glob.glob(filename+"*")
        if len(files) == 0:
            print(f"- MISSING files: {filename}_x.feather")
            continue
        
        convergence_step = 0
        stab_times = []
        concentrations = []
        for trial in range(1,nb_trials+1):
            try:
                df = load_feather(f"{filename}_{trial}", slice=False, N=N, usecols=("step","id","C"))
            except:
                print(f"- MISSING file: {filename}_{trial}.feather")
                break

            convergence_step_trial = 0
            stab_time_trial = np.nan  # stays NaN if the run is not in consensus at its last step
            for t, group in df.iloc[::-1].groupby("step", sort=False):
                values = group["C"].to_numpy()
                estimates = np.round(1 / values).astype(int)
                if np.all(estimates == estimates[0]):
                    convergence_step_trial = t
                    stab_time_trial = t
                else:
                    break
            stab_times.append(stab_time_trial)

            if convergence_step_trial > convergence_step:
                convergence_step = convergence_step_trial

            robot_ids = np.unique(df[["id"]])
            for robot_id in robot_ids:
                df_robot = df[df["id"] == robot_id].sort_values("step")
                if not stop_timestep:
                    axs[i].plot(df_robot["step"].values, df_robot["C"].values, color=color, alpha=0.2, rasterized=True)
                if stop_timestep:
                    series = df_robot["C"].to_numpy()
                    padded = np.full(stop_timestep, np.nan)
                    padded[:min(len(series), stop_timestep)] = series[:stop_timestep]
                    concentrations.append(padded)

        concentrations = np.array(concentrations)
        if stop_timestep:
            convergence_step = min(convergence_step, stop_timestep)
            concentrations = np.array(concentrations).T
            axs[i].plot(np.arange(stop_timestep), concentrations, color=color, alpha=0.3, rasterized=True)
            
        axs[i].grid(True, linestyle='--', alpha=0.5, axis='y')  # horizontal only, as in read_csv.py
        axs[i].set_title(f"ρ = {rho}")

        rlim = stop_timestep if stop_timestep else convergence_step
        axs[i].set_xlim(0,rlim)
        # concentration ticks at sizes N-2..N+1, as in read_csv.py's zoomed panels
        yticks = [1/(N-2), 1/(N-1), 1/N, 1/(N+1)]
        axs[i].set_yticks(yticks, [f"{yt:.3f}" for yt in yticks])
        axs[i].set_ylim(bottom=1/(N+1.5), top=1/(N-2.5))

        axs[i].axhline(1.0/(N-0.5), color="black", ls="--")
        axs[i].axhline(1.0/(N+0.5), color="black", ls="--")

        if rho == 0.05:
            axs[i].set_ylabel("Concentration")
        if i > 0:
            axs[i].tick_params(axis='y', which='both', left=False, labelleft=False)

        if rho == 0.35:
            axs[i].set_xlabel("Time (steps)")

        if rho == 0.8:
            secay = axs[i].secondary_yaxis('right', functions=(conc2size, size2conc))
            secay.set_ylabel('Size estimation')
            secay.set_yticks([N-2, N-1, N, N+1])

        stab_times = np.asarray(stab_times, dtype=float)
        print(f"{axs[i].get_title()}: stabilization times (timesteps) = {stab_times}")
        _mark_stabilization(axs[i], stab_times, on_top=True, in_steps=True)


    fig.suptitle(f"N = {N}, κ = {kappa}")
    fig.savefig(figpath(f"plot_mobile_convergence_kappa{kappa}_N{N}_ploss{p_loss}_{algo}.pdf", supmat_topo))
    plt.show()
     
        
def plot_exchanges_vs_kappa_topo(algo="ADA", kappas=global_kappas, scale_kappa=True, nb_trials=50, supmat_topo=False):
    """
    plot 2 graphes (N=19, 169) nb updates vs kappa pour les topologies souhaitées 
    """
    topo_config = get_topo_config(supmat_topo)
    palette = get_palette(topo_config)

    fig, axs = plt.subplots(1,2,figsize=(TEXT_WIDTH,MIN_FIG_HEIGHT),sharey=True,constrained_layout=True)

    df_conv = load_convergence_df()

    for n, N in enumerate([19,169]):

        proxy_artists = []
        xticks = kappas if scale_kappa else np.arange(len(kappas))

        base = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["p_loss"] == 0.0) &
                       (df_conv["kappa"].isin(kappas)) & (df_conv["step"] > 0)]

        static_keys = set(topo_config)
        static_part = base[(base["topo"] != "mobile") &
                            base.apply(lambda r: (r["topo"], r["pos"]) in static_keys, axis=1)]
        parts = [static_part]

        df = pd.concat(parts, ignore_index=True)
        df["size"] = np.where(df["C"] == 0, np.nan, np.round(1.0 / df["C"]))
        df["exchange"] = df["nb_updates"]
        df["timestep"] = df["step"].astype(float)
        if scale_kappa:
            df["kappa"] = df["kappa"].astype(float)
        else:
            df["kappa"] = pd.Categorical(df["kappa"], categories=kappas, ordered=True)
        df = df.sort_values("kappa")

        df["topo"] = pd.Categorical(df["topo"])
        df_dropped = df.dropna(subset=["topo", "kappa", "pos", "trial", "size", "timestep", "exchange"])
        topo_config_bis = topo_config
        for i, (topo,pos) in enumerate(topo_config_bis):
            df_topo_pos = df[(df["topo"] == topo) & (df["pos"] == pos)]
            df_dropped_topo_pos = df_dropped[(df_dropped["topo"] == topo) & (df_dropped["pos"] == pos)]
            # print(df_topo_pos)
            base_color = palette[i]
            dark_color = mcolors.to_rgb(base_color)
            dark_color = tuple(max(0, c - 0.2) for c in dark_color)

            sns.violinplot(data=df_dropped_topo_pos, x="kappa", y="exchange", color=base_color, saturation=1, width=1 if scale_kappa else 0.5, density_norm="width", cut=0, ax=axs[n], alpha=0.5, native_scale=scale_kappa, inner_kws={"color": base_color}, linewidth=0.6, edgecolor=dark_color)

            medians_by_kappa = df_topo_pos.groupby("kappa", observed=True)["exchange"].median().reindex(kappas)
            axs[n].plot(xticks, medians_by_kappa.to_numpy(), color=dark_color, alpha=0.4, ls=":", lw=1.2)

        axs[n].set_xticks(xticks,labels=kappas, rotation=50 if scale_kappa else 0)
        axs[n].set_xlabel('κ')
        if n == 0:
            axs[n].set_ylabel("Nb updates per agent (avg)")
        else:
            axs[n].tick_params(axis='y', which='both', left=False, labelleft=False)
        axs[n].grid(True, linestyle='--', alpha=0.5, axis='y')

        axs[n].set_yscale("log")
        # yticks = [10,50,100,500,1000,5000] if N == 19 else [500,1000,5000,10000,50000,100000,500000]
        yticks = [10,50,100,500,1000,5000,10000,50000,100000,500000]
        axs[n].set_yticks(yticks)
        axs[n].get_yaxis().set_major_formatter(plt.ScalarFormatter())
        axs[n].set_title(f"N = {N}")

    # fig.suptitle(f"Graph simulations -- N = {N}\nImpact of "+r'$\kappa$'+f" and Topologies on diffusion speed")

    legend_handles = []
    for i, (topo, pos) in enumerate(topo_config):
        topo_label = "annulus" if topo == "annulus" else f"hexa-{pos}" if topo == "hexa-paving" else f"{topo}-{pos}"
        legend_handles.append(Patch(facecolor=palette[i], edgecolor=palette[i], label=topo_label, alpha=0.5))
    axs[1].legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.02, 0.5))

    plt.subplots_adjust(bottom=0.18, right=0.85)

    fig.savefig(figpath(f"plot_kappa_topo_{algo}.pdf", supmat_topo))
    plt.show()

def plot_exchanges_vs_N_topo(algo="ADA", Ns=Ns, kappas=global_kappas, normalize_kappa=0, scale_N=True, scale="lin", regression_on_all_data=True, show_nlogn=False, mosaic=False, nb_trials=50, supmat_topo=False):
    """
    plot les graphes nb updates vs N pour différents kappas et topologies
    """
    topo_config = get_topo_config(supmat_topo)
    palette = get_palette(topo_config)

    if mosaic:
        nb_col = 3
        nb_row = len(kappas)//nb_col + len(kappas)%nb_col
        layout_tags = kappas + ["x" for _ in range(nb_col-len(kappas)%nb_col)] if len(kappas)%nb_col else kappas
        layout = [[f"{layout_tags[i+nb_col*j]}" for i in range(nb_col)] for j in range(len(layout_tags)//nb_col)]
        # print(layout)
        fig, axs = plt.subplot_mosaic(layout, figsize=(TEXT_WIDTH, min(MIN_FIG_HEIGHT*nb_row, MAX_HEIGHT)), sharex=True, constrained_layout=True)
        if "x" in axs:
            axs["x"].set_axis_off()

    df_conv = load_convergence_df()

    for kappa in kappas:

        annotations = []

        static_keys = set(topo_config)
        base = df_conv[(df_conv["algo"] == algo) & (df_conv["kappa"] == kappa) & (df_conv["p_loss"] == 0.0) &
                       (df_conv["N"].isin(Ns)) & (df_conv["step"] > 0) & (df_conv["topo"] != "mobile")]
        df = base[base.apply(lambda r: (r["topo"], r["pos"]) in static_keys, axis=1)].copy()
        df["exchange"] = df["nb_updates"].astype(float)
        df["timestep"] = df["step"].astype(float)
        df = df.dropna(subset=["topo", "N", "pos", "trial", "id", "timestep", "exchange"])

        if mosaic:
            ax = axs[f"{kappa}"]
        else :
            fig, ax = plt.subplots(1,1,figsize=(TEXT_WIDTH/3,MIN_FIG_HEIGHT), constrained_layout=True)

        for i, (topo,pos) in enumerate(topo_config):
            if (topo, pos) not in topo_config:
                continue
            
            color = palette[i]
            if topo == "annulus":
                topo_label = "annulus"  
            elif topo == "hexa-paving":
                topo_label = f"hexa-{pos}"
            else :
                topo_label = f"{topo}-{pos}"

            df_topo_pos = df[(df["topo"] == topo) & (df["pos"] == pos)]
            base_color = palette[i]
            dark_color = mcolors.to_rgb(base_color)
            dark_color = tuple(max(0, c - 0.2) for c in dark_color)

            sns.violinplot(data=df_topo_pos, x="N", y="exchange", color=base_color, saturation=1, width=1 if scale_N else 0.5, density_norm="width", cut=0, ax=ax, alpha=0.5, native_scale=scale_N, inner_kws={"color": base_color}, linewidth=0.6, edgecolor=dark_color)


            data_for_plot = [df_topo_pos.loc[df_topo_pos["N"] == N_val, "exchange"].to_numpy() for N_val in Ns]
            # add trend line following violin centers (use median of each violin)
            medians = [np.median(row) for row in data_for_plot]
            N_sorted, medians_sorted = zip(*sorted(zip(Ns, medians)))
            N_sorted = np.array(N_sorted, dtype=float)
            medians_sorted = np.array(medians_sorted, dtype=float)
            # ax.plot(N_sorted, medians_sorted, color=color, marker='o', linestyle='--', linewidth=2, alpha=1)

            from sklearn.metrics import r2_score

            x_all = []
            y_all = []

            # all data
            if regression_on_all_data:
                for N, values in zip(Ns, data_for_plot):
                    for v in values:
                        x_all.append(N)
                        y_all.append(v)
                x_all = np.array(x_all)
                y_all = np.array(y_all)
            else: # just medians
                x_all = N_sorted
                y_all = medians_sorted

            models = {}
            coeffs_dict = {}

            # O(N)
            try:
                coeffs = np.polyfit(x_all, y_all, 1)
                y_pred = np.polyval(coeffs, x_all)
                models["O(N)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(N)"] = coeffs
            except:
                models["O(N)"] = -np.inf

            # O(N²)
            try:
                coeffs = np.polyfit(x_all**2, y_all, 1)
                y_pred = np.polyval(coeffs, x_all**2)
                models["O(N²)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(N²)"] = coeffs
            except:
                models["O(N²)"] = -np.inf

            # O(N³)
            try:
                coeffs = np.polyfit(x_all**3, y_all, 1)
                y_pred = np.polyval(coeffs, x_all**3)
                models["O(N³)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(N³)"] = coeffs
            except:
                models["O(N³)"] = -np.inf

            # O(log N)
            try:
                coeffs = np.polyfit(np.log(x_all), y_all, 1)
                y_pred = np.polyval(coeffs, np.log(x_all))
                models["O(log N)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(log N)"] = coeffs
            except:
                models["O(log N)"] = -np.inf

            # O(N log N)
            try:
                coeffs = np.polyfit(x_all*np.log(x_all), y_all, 1)
                y_pred = np.polyval(coeffs, x_all*np.log(x_all))
                models["O(N log N)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(N log N)"] = coeffs
            except:
                models["O(N log N)"] = -np.inf

            # O(2^N)
            try:
                coeffs = np.polyfit(x_all, np.log2(y_all), 1)
                y_pred = np.exp2(np.polyval(coeffs, x_all))
                models["O(2^N)"] = r2_score(y_all, y_pred)
                coeffs_dict["O(2^N)"] = coeffs
            except:
                models["O(2^N)"] = -np.inf

            # O(exp(N))
            try:
                coeffs = np.polyfit(x_all, np.log(y_all), 1)
                y_pred = np.exp(np.polyval(coeffs, x_all))
                models["O(exp(N))"] = r2_score(y_all, y_pred)
                coeffs_dict["O(exp(N))"] = coeffs
            except:
                models["O(exp(N))"] = -np.inf

            # best R²
            best_name = max(models, key=models.get)

            if show_nlogn and (topo,pos) == ("hexa-paving","center") and best_name != "O(N log N)":
                # print(models)
                best_name = "O(N log N)"
            best_r2 = models[best_name]

            # regression curve 
            x_dense = np.linspace(np.min(x_all), np.max(x_all)*1.05, 500)  # 500 points to smoothe it out
            a, b = None, None
            if best_name == "O(N)":
                coeffs = coeffs_dict["O(N)"]
                y_dense = np.polyval(coeffs, x_dense)
                a, b = coeffs
                eq_text = f"y = {a:.3f}·N"
                if b < 0:
                    eq_text += f"{b:.3f}"
                else:
                    eq_text += f" + {b:.3f}"

            elif best_name == "O(N²)":
                coeffs = coeffs_dict["O(N²)"]
                y_dense = np.polyval(coeffs, x_dense**2)
                a, b = coeffs
                eq_text = f"y = {a:.3f}·N²"
                if b < 0:
                    eq_text += f"{b:.3f}"
                else:
                    eq_text += f" + {b:.3f}"

            elif best_name == "O(N³)":
                coeffs = coeffs_dict["O(N³)"]
                y_dense = np.polyval(coeffs, x_dense**3)
                a, b = coeffs
                eq_text = f"y = {a:.3f}·N³"
                if b < 0:
                    eq_text += f"{b:.3f}"
                else:
                    eq_text += f" + {b:.3f}"

            elif best_name == "O(log N)":
                coeffs = coeffs_dict["O(log N)"]
                y_dense = np.polyval(coeffs, np.log(x_dense))
                a, b = coeffs
                eq_text = f"y = {a:.3f}·log(N)"
                if b < 0:
                    eq_text += f"{b:.3f}"
                else:
                    eq_text += f" + {b:.3f}"

            elif best_name == "O(N log N)":
                coeffs = coeffs_dict["O(N log N)"]
                y_dense = np.polyval(coeffs, x_dense*np.log(x_dense))
                a, b = coeffs
                eq_text = f"y = {a:.3f}·N·log(N)"
                if b < 0:
                    eq_text += f"{b:.3f}"
                else:
                    eq_text += f" + {b:.3f}"

            elif best_name == "O(2^N)":
                coeffs = coeffs_dict["O(2^N)"]
                y_dense = np.exp2(np.polyval(coeffs, x_dense))
                a, b = coeffs
                eq_text = f"y = 2^({a:.3f}·N"
                if b < 0:
                    eq_text += f"{b:.3f})"
                else:
                    eq_text += f" + {b:.3f})"

            elif best_name == "O(exp(N))":
                coeffs = coeffs_dict["O(exp(N))"]
                y_dense = np.exp(np.polyval(coeffs, x_dense))
                a, b = coeffs
                eq_text = f"y = exp({a:.3f}·N"
                if b < 0:
                    eq_text += f"{b:.3f})"
                else:
                    eq_text += f" + {b:.3f})"

            # tracer la courbe lisse
            ax.plot(x_dense, y_dense, color=color, linestyle='-', linewidth=1.2, alpha=0.6)

            annotations.append({
                # "x": N_sorted[-1],
                # "y": medians_sorted[-1],
                "x": N_sorted[3],
                "y": medians_sorted[3],
                "label": topo_label,
                "topo": topo,
                "pos": pos,
                "best_name": best_name,
                "best_r2": best_r2,
                "equation": eq_text,
                "color": color
            })


        ax.set_xticks(ticks = Ns if scale_N else np.arange(len(Ns)))
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(f"κ = {kappa}")
        ax.grid(True, linestyle='--', alpha=0.5, axis='y')

        y_min = max(0, np.min(df["exchange"]))
        if normalize_kappa == 0.1:
            y_max = 42e4
        elif normalize_kappa == 0.5:
            y_max = 9e4
        else:
            y_max = np.max(df["exchange"])

        ax.set_ylim(y_min*0.95, y_max*1.05)

        if annotations:
            ylim = ax.get_ylim()
            
            annotations_sorted = sorted(annotations, key=lambda a: a["y"], reverse=True)
            # border above center within a topo (near-ties would swap labels between panels)
            pos_rank = {"border": 0, "center": 1}
            for topo in {a["topo"] for a in annotations_sorted}:
                slots = [k for k, a in enumerate(annotations_sorted) if a["topo"] == topo]
                ordered = sorted((annotations_sorted[k] for k in slots), key=lambda a: pos_rank[a["pos"]])
                for k, a in zip(slots, ordered):
                    annotations_sorted[k] = a

            if len(topo_config) < 5:
                y_top = 0.6*ylim[1]
                y_bottom = ylim[0]+0.25*ylim[1]
            else:
                y_top = 0.9*ylim[1]
                y_bottom = ylim[0]+0.25*ylim[1]
            if scale=="log":
                y_positions = np.logspace(y_top, y_bottom, len(topo_config))
            else:
                y_positions = np.linspace(y_top, y_bottom, len(topo_config))

            # placer les annotations
            if scale=="lin":
                for a, y_text in zip(annotations_sorted, y_positions):
                    ax.annotate(
                        f"{a['label']}\n"
                        f"{a['best_name']}  (R²={int(a['best_r2']*1000)/1000})\n"
                        f"${a['equation']}$",
                        xy=(a["x"], a["y"]),
                        xytext=(0, y_text),
                        textcoords="data",
                        color=a["color"],
                        fontsize=ANNOT_MAIN,
                        fontweight="bold",
                        arrowprops=dict(
                            arrowstyle="->",
                            lw=0.6,
                            color=a["color"],
                            alpha=0.5
                        ),
                        ha="left",
                        va="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=a["color"], lw=0.4, alpha=0.8)
                    )

        if scale=="log":
            ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.yaxis.get_major_formatter().set_scientific(True)   # activer écriture scientifique
        ax.yaxis.get_major_formatter().set_powerlimits((4, 4))

        if not mosaic:
            fig_path = figpath(f"fig_{algo}_exchanges_vs_N_{kappa}_{topo_config}", supmat_topo)

            if normalize_kappa:
                fig_path+=f"_normalizeTo{normalize_kappa}"

            if regression_on_all_data:
                fig_path+=f"_allData"
            else:
                fig_path+=f"_medians"

            if scale_N:
                fig_path += "_kappaScale"

            if show_nlogn:
                fig_path += "_nlogn"

            if scale=="lin":
                fig.savefig(fig_path+"_linscale.pdf")
            else:
                fig.savefig(fig_path+"_logscale.pdf")

            plt.show()


    if mosaic:
        fig.supxlabel("N")
        fig.supylabel("Nb updates per agent (avg)")

        fig.savefig(figpath(f"plot_N_complexity_{algo}.pdf", supmat_topo))

        plt.show()


def fmt_value(x):
    if abs(x) < 1e-9:
        return "0"
    elif x >= 1e4:
        exp = math.floor(math.log10(x))
        mantissa = x / 10**exp
        mantissa_str = f"{mantissa:.2f}".rstrip("0").rstrip(".")
        return f"{mantissa_str}e+{exp}"   
    elif x == int(x):
        return f"{int(x)}"
    else:
        return f"{x:.1f}"

def set_measure_colorbar_ticks(cbar, measure, vmin, vmax):
    start_exp = math.floor(math.log10(vmin)) if vmin > 0 else 0
    end_exp = math.floor(math.log10(vmax))
    ticks = []
    for exp in range(start_exp, end_exp + 1):
        multi = [1, 5] if measure == "Median number of updates" else [1]
        for mult in multi:
            tick = mult * (10 ** exp)
            if tick >= vmin and tick <= vmax and tick != 1:
                ticks.append(tick)
    ticks = sorted(set(ticks))
    if len(ticks) == 0:
        ticks = [int(vmin), int(vmax)]
    if vmin == 0:
        ticks.append(0)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([fmt_value(tick) for tick in ticks])


def holm_adjust(pvals):
    """Holm-Bonferroni, NaN ignored (returned as NaN)"""
    pvals = np.asarray(pvals, dtype=float)
    adjusted = np.full_like(pvals, np.nan)
    valid_idx = np.flatnonzero(~np.isnan(pvals))
    n = len(valid_idx)
    if n == 0:
        return adjusted
    order = valid_idx[np.argsort(pvals[valid_idx])]
    running_max = 0.0
    for rank, idx in enumerate(order, start=1):
        running_max = max(running_max, (n - rank + 1) * pvals[idx])
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def fmt_value_latex(x):
    """LaTeX fmt: m x 10^e"""
    if abs(x) >= 1e4:
        exp = math.floor(math.log10(x))
        mantissa = f"{x / 10**exp:.2f}".rstrip("0").rstrip(".")
        return f"${mantissa}\\times10^{{{exp}}}$"
    return fmt_value(x)

def write_heatmap_tables(df_heatmap, algo, N, topo_config, kappas, p_losses, measures, supmat_topo=False):
    """
    one LaTeX table per measure (cf plot_heatmap_kappa_ploss): rows topo x kappa, cols p_loss x (median, IQR)
    best kappa in bold, % valid as superscript, '--' = no valid run. needs booktabs
    """
    for measure, measure_short in measures.items():
        lines = []
        lines.append("% generated by read_feather.write_heatmap_tables -- do not edit by hand")
        lines.append("\\begin{tabular}{ll" + "rr" * len(p_losses) + "}")
        lines.append("\\toprule")
        lines.append(" & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$p_\\mathrm{{loss}}={p}$}}" for p in p_losses) + " \\\\")
        lines.append(" ".join(f"\\cmidrule(lr){{{3+2*k}-{4+2*k}}}" for k in range(len(p_losses))))
        lines.append("Topology & $\\kappa$ & " + " & ".join(["Median & IQR"] * len(p_losses)) + " \\\\")
        lines.append("\\midrule")

        for i, (topo, pos) in enumerate(topo_config):
            topo_label = "annulus" if topo == "annulus" else f"hexa-{pos}" if topo == "hexa-paving" else f"{topo}-{pos}"
            df_tp = df_heatmap[(df_heatmap["topo"] == topo) & (df_heatmap["pos"] == pos)].set_index(["kappa", "p_loss"])
            # best kappa per p_loss (as on heatmap)
            best = {}
            for p in p_losses:
                col = df_tp.xs(p, level="p_loss")
                col = col.loc[col["nb_valid"] > 0, measure]
                best[p] = col.min() if len(col) else np.nan

            for k, kappa in enumerate(kappas):
                cells = []
                for p in p_losses:
                    row = df_tp.loc[(kappa, p)]
                    if row["nb_valid"] == 0 or pd.isna(row[measure]):
                        cells += ["--", "--"]
                        continue
                    med = fmt_value_latex(row[measure])
                    if row[measure] == best[p]:
                        med = f"\\textbf{{{med}}}"
                    if 0 < row["nb_runs"] and row["nb_valid"] < row["nb_runs"]:
                        med += f"$^{{{int(100 * row['nb_valid'] / row['nb_runs'])}\\%}}$"
                    iqr = fmt_value_latex(row[f"{measure}_IQR"]) if pd.notna(row[f"{measure}_IQR"]) else "--"
                    cells += [med, iqr]
                lines.append(f"{topo_label if k == 0 else ''} & {kappa} & " + " & ".join(cells) + " \\\\")
            lines.append("\\midrule" if i < len(topo_config) - 1 else "\\bottomrule")

        lines.append("\\end{tabular}")
        path = figpath(f"table_performance_N{N}_{algo}_{measure_short}.tex", supmat_topo)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"table written: {path}")

def plot_heatmap_kappa_ploss(algo="ADA", N=19, kappas=global_kappas, p_losses=p_losses, nb_trials=50, supmat_topo=False):
    """
    plot 2 heatmaps par topologies : medae vs kappa vs p_loss, nb updates vs kappa vs p_loss
    """
    topo_config = get_topo_config(supmat_topo)
    palette = sns.color_palette("rocket_r", as_cmap=True)

    df_conv = load_convergence_df()

    all_data_heatmap = {"topo":[], "pos":[], "kappa":[], "p_loss":[], "Median absolute error":[], "Median number of updates":[], "Median absolute error_IQR":[], "Median number of updates_IQR":[], "nb_valid":[], "nb_runs":[]}
    for i, (topo,pos) in enumerate(topo_config):
        for j, kappa in enumerate(kappas):
            for p_loss in p_losses:
                sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                              (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == topo) & (df_conv["pos"] == pos)]
                label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} {topo}-{pos}"
                all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                size_true = np.full_like(all_concentrations, N)
                size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0), np.round(1/all_concentrations).astype(int), np.nan)
                # print(size_real)
                nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                # print(nb_valid)

                # if topo == "line":
                #     print(all_concentrations)
                #     print(size_real)

                proportion_nan = np.isnan(size_real).mean()

                if proportion_nan == 1.0:
                    # print(all_concentrations)
                    # print(size_real)
                    error = np.nan
                    error_iqr = np.nan
                else:
                    mask = ~np.isnan(size_real)
                    error = median_absolute_error(size_true[mask], size_real[mask])
                    abs_errors = np.abs(size_true[mask] - size_real[mask])
                    error_iqr = np.percentile(abs_errors, 75) - np.percentile(abs_errors, 25)

                exchange = np.nanmedian(all_exchanges)
                exchange_iqr = np.nanpercentile(all_exchanges, 75) - np.nanpercentile(all_exchanges, 25)
                data_converged = {"topo":[topo], "pos":[pos], "kappa":[kappa], "p_loss":[p_loss], "Median absolute error":[error], "Median number of updates":[exchange], "Median absolute error_IQR":[error_iqr], "Median number of updates_IQR":[exchange_iqr], "nb_valid":[nb_valid], "nb_runs":[nb_runs]}

                for key in all_data_heatmap:
                    all_data_heatmap[key].extend(data_converged[key])
    

    # exit()
    

    df_heatmap = pd.DataFrame(data=all_data_heatmap)
    # print(df_heatmap)

    # one fig per measure (cells too narrow otherwise)
    measures = {"Median absolute error": "error", "Median number of updates": "updates"}
    write_heatmap_tables(df_heatmap, algo, N, topo_config, kappas, p_losses, measures, supmat_topo)
    for measure, measure_short in measures.items():
        # topos as rows, 0.9*MAX_HEIGHT to leave room for caption
        fig, axs = plt.subplots(len(topo_config), 1, figsize=(TEXT_WIDTH, min(MIN_FIG_HEIGHT * len(topo_config), 0.9 * MAX_HEIGHT)),
                                 sharex=True, sharey=True, constrained_layout=True, squeeze=False)
        j = 0
        vmin = np.nanmin(df_heatmap[measure])
        vmax = np.nanmax(df_heatmap[measure])
        fmt = ".g"
        norm_j = mcolors.SymLogNorm(linthresh=10, linscale=1, vmin=vmin, vmax=vmax)
        cmap_obj = plt.colormaps.get_cmap(palette)

        for i, (topo, pos) in enumerate(topo_config):
            if topo == "annulus":
                topo_label = "annulus"
            elif topo == "hexa-paving":
                topo_label = f"hexa-{pos}"
            else:
                topo_label = f"{topo}-{pos}"

            ax = axs[i, j]
            df_topo_pos = df_heatmap[(df_heatmap["topo"] == topo) & (df_heatmap["pos"] == pos)]
            df_data_topo_pos = df_topo_pos.pivot(index="p_loss", columns="kappa", values=measure)
            df_data_topo_pos = df_data_topo_pos.iloc[::-1]
            df_valid_topo_pos = df_topo_pos.pivot(index="p_loss", columns="kappa", values="nb_valid")
            df_valid_topo_pos = df_valid_topo_pos.iloc[::-1]
            df_runs_topo_pos = df_topo_pos.pivot(index="p_loss", columns="kappa", values="nb_runs")
            df_runs_topo_pos = df_runs_topo_pos.iloc[::-1]
            df_iqr_topo_pos = df_topo_pos.pivot(index="p_loss", columns="kappa", values=f"{measure}_IQR")
            df_iqr_topo_pos = df_iqr_topo_pos.iloc[::-1]

            mask = df_valid_topo_pos == 0
            sns.heatmap(
                data=df_data_topo_pos,
                ax=ax,
                cmap=palette,
                vmin=vmin,
                vmax=vmax,
                cbar=False,
                norm=norm_j,
                annot=False,
                fmt=fmt,
                annot_kws={"fontsize": 16},
            )

            for y, row_label in enumerate(df_data_topo_pos.index):
                for x, col_label in enumerate(df_data_topo_pos.columns):
                    cell_value = df_data_topo_pos.iloc[y, x]
                    normalized_value = norm_j(cell_value)
                    cell_color = cmap_obj(normalized_value)[:3] if not mask.iloc[y, x] else mcolors.to_rgb("lightgrey")
                    luminance = 0.299*cell_color[0] + 0.587*cell_color[1] + 0.114*cell_color[2]
                    text_color = "white" if luminance < 0.5 else "black"

                    nb_runs = df_runs_topo_pos.iloc[y, x]
                    nb_valid = df_valid_topo_pos.iloc[y, x]
                    if not mask.iloc[y, x]:
                        ax.text(x + 0.5, y + 0.45, fmt_value(cell_value), ha="center", va="center",
                            fontweight="bold", fontsize=BASE_FONT_SIZE, color=text_color)
                        iqr_value = df_iqr_topo_pos.iloc[y, x]
                        if pd.notna(iqr_value):
                            ax.text(x + 0.5, y + 0.8, f"IQR {fmt_value(iqr_value)}", ha="center", va="center",
                                fontsize=0.85 * BASE_FONT_SIZE, color=text_color)
                        if nb_valid < nb_runs and nb_runs > 0:
                            pct = int(100 * nb_valid / nb_runs)
                            ax.text(x + 0.97, y + 0.04, f"{pct}%", ha="right", va="top",
                                    fontsize=0.85 * BASE_FONT_SIZE, color=text_color)

            # grey hatches (PDF ignores hatch alpha -> black)
            hatch_color = "0.6"
            soft_hash_mask = df_valid_topo_pos < df_runs_topo_pos
            for y in range(df_data_topo_pos.shape[0]):
                for x in range(df_data_topo_pos.shape[1]):
                    if mask.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                             facecolor="lightgray", edgecolor=hatch_color)
                        ax.add_patch(rect)
                    else:
                        cell_value = df_data_topo_pos.iloc[y, x]
                        normalized_value = norm_j(cell_value)
                        cell_color = cmap_obj(normalized_value)[:3]
                        if soft_hash_mask.iloc[y, x]:
                            rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                                 facecolor='none', edgecolor=hatch_color)
                            ax.add_patch(rect)

            # best kappa per p_loss among cells w/ >= 1 valid run (cf write_heatmap_tables)
            df_data_valid = df_data_topo_pos.where(~mask)
            best_mask = df_data_valid.eq(df_data_valid.min(axis=1), axis=0)
            for y, x in zip(*np.where(best_mask.values)):
                rect = plt.Rectangle((x, y), 1, 1, fill=False, edgecolor="limegreen", linewidth=3)
                ax.add_patch(rect)

            if i == 0:
                ax.set_title(measure)
            if j == 0:
                ax.set_ylabel(f"{topo_label}\np_loss")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("")
            ax.tick_params(rotation=0, axis='both', which='both', length=0)

        sm = plt.cm.ScalarMappable(cmap=palette, norm=norm_j)
        cbar = fig.colorbar(sm, ax=axs[:, j], pad=0.01, aspect=60)
        cbar.outline.set_visible(False)
        set_measure_colorbar_ticks(cbar, measure, vmin, vmax)

        fig.supxlabel('κ')
        fig.suptitle(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}")

        with plt.rc_context({"hatch.linewidth": 0.5}):  # read at save time in matplotlib < 3.10
            fig.savefig(figpath(f"plot_performance_N{N}_{algo}_{measure_short}.pdf", supmat_topo))
        plt.show()


def plot_dynamic_rho(N=19, algo="ADA", kappas=global_kappas, rhos=rhos, speed=2.0, tr=tr, nb_trials=50, supmat_topo=False):
    """
    plot 2 heatmaps : medae vs kappa vs rho, nb_updates vs kappa vs rho
    """
    topo_config = get_topo_config(supmat_topo)
    palette = sns.color_palette("rocket_r", as_cmap=True)
    df_conv = load_convergence_df()

    topo_config_mobile = [("mobile", f"{rho}") for rho in rhos]
    topo_config_bis = topo_config + topo_config_mobile

    # canonical column order for x-axis
    topo_labels_order = []
    for (topo, pos) in topo_config:
        if topo == "annulus":
            topo_labels_order.append("annulus")
        elif topo == "hexa-paving":
            topo_labels_order.append(f"hexa\n{pos}")
        else:
            topo_labels_order.append(f"{topo}\n{pos}")
    for rho in rhos:
        topo_labels_order.append(f"ρ={rho}")

    measures = ["Median absolute error", "Median number of updates"]
    for p_loss in p_losses:
        all_data_heatmap = {"N":[], "topo_label":[], "topo":[], "pos":[], "rho":[], "kappa":[], "Median absolute error":[], "Median number of updates":[], "Median absolute error_IQR":[], "Median number of updates_IQR":[], "nb_valid":[], "nb_runs":[]}

        for kappa in kappas:
            for (topo, pos) in topo_config_bis:
                # print(f"Processing N={N} {topo} {pos} kappa={kappa}")
                rho = pos if topo == "mobile" else 1
                if topo == "mobile":
                    topo_label = f"ρ={rho}"
                elif topo == "annulus":
                    topo_label = "annulus"
                elif topo == "hexa-paving":
                    topo_label = f"hexa\n{pos}"
                else:
                    topo_label = f"{topo}\n{pos}"

                sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) & (df_conv["p_loss"] == p_loss)]
                if topo == "mobile":
                    sub = sub[(sub["topo"] == "mobile") & (sub["rho"] == float(rho)) & (sub["speed"] == speed) & (sub["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"
                else:
                    sub = sub[(sub["topo"] == topo) & (sub["pos"] == pos)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} {topo}-{pos}"

                all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                size_true = np.full_like(all_concentrations, N)
                size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0), np.round(1 / all_concentrations).astype(int), np.nan)
                nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                proportion_nan = np.isnan(size_real).mean()
                if proportion_nan == 1.0:
                    error = np.nan
                    error_iqr = np.nan
                else:
                    mask = ~np.isnan(size_real)
                    error = median_absolute_error(size_true[mask], size_real[mask])
                    abs_errors = np.abs(size_true[mask] - size_real[mask])
                    error_iqr = np.percentile(abs_errors, 75) - np.percentile(abs_errors, 25)

                exchange = np.nanmedian(all_exchanges)
                exchange_iqr = np.nanpercentile(all_exchanges, 75) - np.nanpercentile(all_exchanges, 25)
                data_converged = {"N": [N], "topo_label": [topo_label], "topo": [topo], "pos": [pos], "kappa": [kappa], "rho": [rho], "Median absolute error": [error], "Median number of updates": [exchange], "Median absolute error_IQR": [error_iqr], "Median number of updates_IQR": [exchange_iqr], "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                for key in all_data_heatmap:
                    all_data_heatmap[key].extend(data_converged[key])

        df_heatmap = pd.DataFrame(data=all_data_heatmap)
        # print(df_heatmap)

        cmap_obj = plt.colormaps.get_cmap("rocket_r")
        df_N = df_heatmap[df_heatmap["N"] == N]

        fig, axs = plt.subplots(len(measures), 1, figsize=(TEXT_WIDTH, 2*MIN_FIG_HEIGHT), sharex=True, constrained_layout=True)
        if len(measures) == 1:
            axs = [axs]

        for j, (measure, ax) in enumerate(zip(measures, axs)):
            vmin = np.nanmin(df_heatmap[measure])
            vmax = np.nanmax(df_heatmap[measure])
            if vmin == vmax:  # e.g. Median absolute error is uniformly 0 when p_loss = 0.0
                vmax = vmin + 1
            norm_j = mcolors.SymLogNorm(linthresh=10, linscale=1, vmin=vmin, vmax=vmax)

            df_pivot = df_N.pivot(index="kappa", columns="topo_label", values=measure)
            df_pivot = df_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_valid_pivot = df_N.pivot(index="kappa", columns="topo_label", values="nb_valid")
            df_valid_pivot = df_valid_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_runs_pivot = df_N.pivot(index="kappa", columns="topo_label", values="nb_runs")
            df_runs_pivot = df_runs_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_iqr_pivot = df_N.pivot(index="kappa", columns="topo_label", values=f"{measure}_IQR")
            df_iqr_pivot = df_iqr_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            sns.heatmap(
                data=df_pivot,
                ax=ax,
                cmap=palette,
                vmin=vmin,
                vmax=vmax,
                cbar=False,
                norm=norm_j,
                annot=False,
            )

            mask_nan = df_valid_pivot == 0
            soft_hash_mask = df_valid_pivot < df_runs_pivot

            for y in range(df_pivot.shape[0]):
                for x in range(df_pivot.shape[1]):
                    cell_value = df_pivot.iloc[y, x]
                    if pd.isna(cell_value) or mask_nan.iloc[y, x]:
                        continue
                    normalized_value = float(norm_j(float(cell_value)))
                    cell_color = np.asarray(cmap_obj(normalized_value)).flatten()[:3]
                    luminance = 0.299 * cell_color[0] + 0.587 * cell_color[1] + 0.114 * cell_color[2]
                    text_color = "white" if luminance < 0.5 else "black"
                    ax.text(x + 0.5, y + 0.4, fmt_value(cell_value), ha="center", va="center",
                            fontweight="bold", fontsize=ANNOT_MAIN, color=text_color)
                    iqr_value = df_iqr_pivot.iloc[y, x]
                    if pd.notna(iqr_value):
                        ax.text(x + 0.5, y + 0.68, f"IQR {fmt_value(iqr_value)}", ha="center", va="center",
                                fontsize=ANNOT_SUB, color=text_color, alpha=0.8)
                    nb_runs_val = df_runs_pivot.iloc[y, x]
                    nb_valid_val = df_valid_pivot.iloc[y, x]
                    if nb_valid_val < nb_runs_val and nb_runs_val > 0:
                        pct = int(100 * nb_valid_val / nb_runs_val)
                        ax.text(x + 0.85, y + 0.20, f"{pct}%", ha="center", va="center",
                                fontsize=ANNOT_PCT, color=text_color)

            best_mask = df_pivot.eq(df_pivot.min(axis=0))
            for y, x in zip(*np.where(best_mask.values)):
                rect = plt.Rectangle((x, y), 1, 1, fill=False, edgecolor="limegreen", linewidth=3)
                ax.add_patch(rect)

            for y in range(df_pivot.shape[0]):
                for x in range(df_pivot.shape[1]):
                    if mask_nan.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                            facecolor="lightgray", edgecolor=(0, 0, 0, 0.5))
                        ax.add_patch(rect)
                    elif soft_hash_mask.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                            facecolor='none', edgecolor=(0, 0, 0, 0.35))
                        ax.add_patch(rect)

            ax.set_xlabel("")
            ax.set_ylabel(f"{measure}\nκ")
            ax.tick_params(rotation=0, axis='both', which='both', length=0)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=40)
            ax.axvline(x=len(topo_config), color="black")

            if j == len(measures) - 1:
                sec = ax.secondary_xaxis(location=0)
                sec.set_xticks([len(topo_config)/2, len(topo_config)+len(topo_config_mobile)/2], labels=['\n\n\n\nStatic topologies', '\n\n\n\nMobile topologies'])
                sec2 = ax.secondary_xaxis(location=0)
                sec2.set_xticks([len(topo_config)], labels=[])
                sec2.tick_params('x', length=60, width=1.5)

            sm = plt.cm.ScalarMappable(cmap=palette, norm=norm_j)
            cbar = fig.colorbar(sm, ax=ax, pad=0.02)
            cbar.outline.set_visible(False)
            set_measure_colorbar_ticks(cbar, measure, vmin, vmax)

        fig.suptitle(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}, p_loss = {p_loss}, speed = {speed} cm/s")
        fig.savefig(figpath(f"plot_rho_performance_N{N}_ploss{p_loss}_speed{speed}_{algo}.pdf", supmat_topo))
        plt.show()


def plot_dynamic_speed(N=19, algo="ADA", kappas=global_kappas, p_losses=[0.0], speeds=speeds, rho=0.3, tr=tr, nb_trials=50, supmat_topo=False):
    """
    plot 2 heatmaps : medae vs kappa vs speed, nb_updates vs kappa vs speed
    """
    topo_config = get_topo_config(supmat_topo)
    palette = sns.color_palette("rocket_r", as_cmap=True)
    df_conv = load_convergence_df()

    topo_config_mobile = [("mobile", f"{speed}") for speed in speeds]
    topo_config_bis = topo_config + topo_config_mobile

    # canonical column order for x-axis
    topo_labels_order = []
    for (topo, pos) in topo_config:
        if topo == "annulus":
            topo_labels_order.append("annulus")
        elif topo == "hexa-paving":
            topo_labels_order.append(f"hexa\n{pos}")
        else:
            topo_labels_order.append(f"{topo}\n{pos}")
    for speed in speeds:
        topo_labels_order.append(f"s={speed}")

    measures = ["Median absolute error", "Median number of updates"]
    for p_loss in p_losses:
        all_data_heatmap = {"N":[], "topo_label":[], "topo":[], "pos":[], "speed":[], "kappa":[], "Median absolute error":[], "Median number of updates":[], "Median absolute error_IQR":[], "Median number of updates_IQR":[], "nb_valid":[], "nb_runs":[]}

        for kappa in kappas:
            for (topo, pos) in topo_config_bis:
                # print(f"Processing N={N} {topo} {pos} kappa={kappa}")
                speed = pos if topo == "mobile" else 1
                if topo == "mobile":
                    topo_label = f"s={speed}"
                elif topo == "annulus":
                    topo_label = "annulus"
                elif topo == "hexa-paving":
                    topo_label = f"hexa\n{pos}"
                else:
                    topo_label = f"{topo}\n{pos}"

                sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) & (df_conv["p_loss"] == p_loss)]
                if topo == "mobile":
                    sub = sub[(sub["topo"] == "mobile") & (sub["speed"] == float(speed)) & (sub["rho"] == rho) & (sub["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"
                else:
                    sub = sub[(sub["topo"] == topo) & (sub["pos"] == pos)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} {topo}-{pos}"

                all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                size_true = np.full_like(all_concentrations, N)
                size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0), np.round(1 / all_concentrations).astype(int), np.nan)
                nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                proportion_nan = np.isnan(size_real).mean()
                if proportion_nan == 1.0:
                    error = np.nan
                    error_iqr = np.nan
                else:
                    mask = ~np.isnan(size_real)
                    error = median_absolute_error(size_true[mask], size_real[mask])
                    abs_errors = np.abs(size_true[mask] - size_real[mask])
                    error_iqr = np.percentile(abs_errors, 75) - np.percentile(abs_errors, 25)

                exchange = np.nanmedian(all_exchanges)
                exchange_iqr = np.nanpercentile(all_exchanges, 75) - np.nanpercentile(all_exchanges, 25)
                data_converged = {"N": [N], "topo_label": [topo_label], "topo": [topo], "pos": [pos], "kappa": [kappa], "speed": [speed], "Median absolute error": [error], "Median number of updates": [exchange], "Median absolute error_IQR": [error_iqr], "Median number of updates_IQR": [exchange_iqr], "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                for key in all_data_heatmap:
                    all_data_heatmap[key].extend(data_converged[key])

        df_heatmap = pd.DataFrame(data=all_data_heatmap)
        # print(df_heatmap)

        cmap_obj = plt.colormaps.get_cmap("rocket_r")
        df_N = df_heatmap[df_heatmap["N"] == N]

        fig, axs = plt.subplots(len(measures), 1, figsize=(TEXT_WIDTH, 2*MIN_FIG_HEIGHT), sharex=True, constrained_layout=True)
        if len(measures) == 1:
            axs = [axs]

        for j, (measure, ax) in enumerate(zip(measures, axs)):
            vmin = np.nanmin(df_heatmap[measure])
            vmax = np.nanmax(df_heatmap[measure])
            if vmin == vmax:  # e.g. Median absolute error is uniformly 0 when p_loss = 0.0
                vmax = vmin + 1
            norm_j = mcolors.SymLogNorm(linthresh=10, linscale=1, vmin=vmin, vmax=vmax)

            df_pivot = df_N.pivot(index="kappa", columns="topo_label", values=measure)
            df_pivot = df_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_valid_pivot = df_N.pivot(index="kappa", columns="topo_label", values="nb_valid")
            df_valid_pivot = df_valid_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_runs_pivot = df_N.pivot(index="kappa", columns="topo_label", values="nb_runs")
            df_runs_pivot = df_runs_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            df_iqr_pivot = df_N.pivot(index="kappa", columns="topo_label", values=f"{measure}_IQR")
            df_iqr_pivot = df_iqr_pivot.reindex(columns=topo_labels_order).iloc[::-1]

            sns.heatmap(
                data=df_pivot,
                ax=ax,
                cmap=palette,
                vmin=vmin,
                vmax=vmax,
                cbar=False,
                norm=norm_j,
                annot=False,
            )

            mask_nan = df_valid_pivot == 0
            soft_hash_mask = df_valid_pivot < df_runs_pivot

            for y in range(df_pivot.shape[0]):
                for x in range(df_pivot.shape[1]):
                    cell_value = df_pivot.iloc[y, x]
                    if pd.isna(cell_value) or mask_nan.iloc[y, x]:
                        continue
                    normalized_value = float(norm_j(float(cell_value)))
                    cell_color = np.asarray(cmap_obj(normalized_value)).flatten()[:3]
                    luminance = 0.299 * cell_color[0] + 0.587 * cell_color[1] + 0.114 * cell_color[2]
                    text_color = "white" if luminance < 0.5 else "black"
                    ax.text(x + 0.5, y + 0.4, fmt_value(cell_value), ha="center", va="center",
                            fontweight="bold", fontsize=ANNOT_MAIN, color=text_color)
                    iqr_value = df_iqr_pivot.iloc[y, x]
                    if pd.notna(iqr_value):
                        ax.text(x + 0.5, y + 0.68, f"IQR {fmt_value(iqr_value)}", ha="center", va="center",
                                fontsize=ANNOT_SUB, color=text_color, alpha=0.8)
                    nb_runs_val = df_runs_pivot.iloc[y, x]
                    nb_valid_val = df_valid_pivot.iloc[y, x]
                    if nb_valid_val < nb_runs_val and nb_runs_val > 0:
                        pct = int(100 * nb_valid_val / nb_runs_val)
                        ax.text(x + 0.85, y + 0.20, f"{pct}%", ha="center", va="center",
                                fontsize=ANNOT_PCT, color=text_color)

            best_mask = df_pivot.eq(df_pivot.min(axis=0))
            for y, x in zip(*np.where(best_mask.values)):
                rect = plt.Rectangle((x, y), 1, 1, fill=False, edgecolor="limegreen", linewidth=3)
                ax.add_patch(rect)

            for y in range(df_pivot.shape[0]):
                for x in range(df_pivot.shape[1]):
                    if mask_nan.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                            facecolor="lightgray", edgecolor=(0, 0, 0, 0.5))
                        ax.add_patch(rect)
                    elif soft_hash_mask.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                            facecolor='none', edgecolor=(0, 0, 0, 0.35))
                        ax.add_patch(rect)

            ax.set_xlabel("")
            ax.set_ylabel(f"{measure}\nκ")
            ax.tick_params(rotation=0, axis='both', which='both', length=0)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=40)
            ax.axvline(x=len(topo_config), color="black")

            if j == len(measures) - 1:
                sec = ax.secondary_xaxis(location=0)
                sec.set_xticks([len(topo_config)/2, len(topo_config)+len(topo_config_mobile)/2], labels=['\n\n\n\nStatic topologies', '\n\n\n\nMobile topologies'])
                sec2 = ax.secondary_xaxis(location=0)
                sec2.set_xticks([len(topo_config)], labels=[])
                sec2.tick_params('x', length=60, width=1.5)

            sm = plt.cm.ScalarMappable(cmap=palette, norm=norm_j)
            cbar = fig.colorbar(sm, ax=ax, pad=0.02)
            cbar.outline.set_visible(False)
            set_measure_colorbar_ticks(cbar, measure, vmin, vmax)

        fig.suptitle(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}, p_loss = {p_loss}, ρ = {rho}")
        fig.savefig(figpath(f"plot_speed_performance_N{N}_ploss{p_loss}_rho{rho}_{algo}.pdf", supmat_topo))
        plt.show()


def plot_optimal_kappa_speed_rho(N=19, algo="ADA", kappas=global_kappas, p_losses=[0.0], rhos=rhos, speeds=speeds, tr=tr, nb_trials=50):
    """
    plot kappa* vs rho vs speed
    """
    kappa_cmap = "viridis"
    df_conv = load_convergence_df()

    rhos_sorted = sorted(rhos)
    speeds_sorted = sorted(speeds)
    kappas_sorted = sorted(kappas)
    kappa_vmin, kappa_vmax = kappas_sorted[0], kappas_sorted[-1]

    for p_loss in p_losses:
        # one row per (rho, speed, kappa)
        all_data = {"rho":[], "speed":[], "kappa":[], "Median number of updates":[], "nb_valid":[], "nb_runs":[]}

        for rho in rhos_sorted:
            for speed in speeds_sorted:
                for kappa in kappas_sorted:
                    sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                  (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == "mobile") &
                                  (df_conv["rho"] == rho) & (df_conv["speed"] == speed) & (df_conv["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"

                    all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                    size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0),
                                          np.round(1 / all_concentrations).astype(int), np.nan)
                    nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                    exchange = np.nanmedian(all_exchanges)

                    data = {"rho": [rho], "speed": [speed], "kappa": [kappa],
                            "Median number of updates": [exchange], "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                    for key in all_data:
                        all_data[key].extend(data[key])

        df = pd.DataFrame(all_data)

        # kappa* = argmin updates per (rho, speed) (tie -> median kappa)
        best_kappa = np.full((len(rhos_sorted), len(speeds_sorted)), np.nan)
        best_exchange = np.full_like(best_kappa, np.nan)
        nb_valid_grid = np.zeros_like(best_kappa)
        nb_runs_grid = np.zeros_like(best_kappa)
        has_data_grid = np.zeros_like(best_kappa, dtype=bool)
        all_tie_grid = np.zeros_like(best_kappa, dtype=bool)

        for yi, rho in enumerate(rhos_sorted):
            for xi, speed in enumerate(speeds_sorted):
                cell = df[(df["rho"] == rho) & (df["speed"] == speed)].dropna(subset=["Median number of updates"])
                if cell.empty:
                    continue

                has_data_grid[yi, xi] = True
                min_val = cell["Median number of updates"].min()
                tied = cell[np.isclose(cell["Median number of updates"], min_val, rtol=1e-6, atol=1e-9)]
                tied_kappas = sorted(tied["kappa"].tolist())

                if len(tied_kappas) == len(kappas_sorted):
                    # all kappas equal -> "All"
                    all_tie_grid[yi, xi] = True
                    continue

                median_kappa = tied_kappas[len(tied_kappas) // 2]
                best_row = tied[tied["kappa"] == median_kappa].iloc[0]
                best_kappa[yi, xi] = median_kappa
                best_exchange[yi, xi] = best_row["Median number of updates"]
                nb_valid_grid[yi, xi] = best_row["nb_valid"]
                nb_runs_grid[yi, xi] = best_row["nb_runs"]

        df_kappa = pd.DataFrame(best_kappa, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_exchange = pd.DataFrame(best_exchange, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_valid = pd.DataFrame(nb_valid_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_runs = pd.DataFrame(nb_runs_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_has_data = pd.DataFrame(has_data_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_all_tie = pd.DataFrame(all_tie_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]

        fig, ax = plt.subplots(1, 1, figsize=(TEXT_WIDTH/3,MIN_FIG_HEIGHT), constrained_layout=True)

        kappa_cmap_obj = plt.colormaps.get_cmap(kappa_cmap)
        kappa_norm = mcolors.Normalize(vmin=kappa_vmin, vmax=kappa_vmax)

        sns.heatmap(data=df_kappa, ax=ax, cmap=kappa_cmap, vmin=kappa_vmin, vmax=kappa_vmax, cbar=False, annot=False)

        for y in range(df_kappa.shape[0]):
            for x in range(df_kappa.shape[1]):
                if not df_has_data.iloc[y, x]:
                    rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                         facecolor="lightgray", edgecolor=(0, 0, 0, 0.5))
                    ax.add_patch(rect)
                    continue

                if df_all_tie.iloc[y, x]:
                    rect = plt.Rectangle((x, y), 1, 1, fill=True, facecolor="plum",
                                         edgecolor=(0, 0, 0, 0.3), linewidth=1)
                    ax.add_patch(rect)
                    ax.text(x + 0.5, y + 0.35, "All", ha="center", va="center",
                            fontweight="bold", fontsize=ANNOT_MAIN, color="black")
                    continue

                cell_kappa = df_kappa.iloc[y, x]
                cell_color = kappa_cmap_obj(kappa_norm(cell_kappa))[:3]
                luminance = 0.299 * cell_color[0] + 0.587 * cell_color[1] + 0.114 * cell_color[2]
                text_color = "white" if luminance < 0.5 else "black"

                ax.text(x + 0.5, y + 0.35, f"{cell_kappa:g}", ha="center", va="center",
                        fontweight="bold", fontsize=ANNOT_MAIN, color=text_color)
                ax.text(x + 0.5, y + 0.70, fmt_value(df_exchange.iloc[y, x]), ha="center", va="center",
                        fontsize=ANNOT_SUB, color=text_color, alpha=0.8)

                nb_valid_yx = df_valid.iloc[y, x]
                nb_runs_yx = df_runs.iloc[y, x]
                if nb_valid_yx < nb_runs_yx and nb_runs_yx > 0:
                    pct = int(100 * nb_valid_yx / nb_runs_yx)
                    ax.text(x + 0.85, y + 0.20, f"{pct}%", ha="center", va="center",
                            fontsize=ANNOT_SUB, color=text_color)

        ax.set_title(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}, p_loss = {p_loss}")
        ax.set_xlabel("Speed (cm/step)")
        ax.set_ylabel("ρ")
        ax.tick_params(rotation=0, axis='both', which='both', length=0)

        sm_kappa = plt.cm.ScalarMappable(cmap=kappa_cmap, norm=kappa_norm)
        cbar_kappa = fig.colorbar(sm_kappa, ax=ax, pad=0.02)
        cbar_kappa.outline.set_visible(False)
        cbar_kappa.set_ticks(kappas_sorted)
        cbar_kappa.set_ticklabels([f"{k:g}" for k in kappas_sorted])
        cbar_kappa.set_label("κ*")

        fig.savefig(figpath(f"plot_optimal_kappa_mobile_N{N}_ploss{p_loss}_{algo}.pdf"))
        plt.show()


def plot_optimal_kappa_topo_ploss(Ns=[19, 169], algos=["ADA", "PS"], kappas=global_kappas, p_losses=p_losses, tr=tr, nb_trials=50, supmat_topo=False, alpha=0.05):
    """
    plot kappa* vs topo vs p_loss pour N = 19, 169 (une ligne par N), un algo par colonne
    kappa* : min erreur, puis min updates, puis max nb_valid
    2 algos : Mann-Whitney par essai sur l'erreur, puis sur les updates si non signif.
    pastille rouge = algo signif. meilleur (Holm sur toute la fig)
    """
    topo_config = get_topo_config(supmat_topo)
    kappa_cmap = "viridis"
    df_conv = load_convergence_df()
    compare = len(algos) > 1
    primary_algo = algos[0]

    kappas_sorted = sorted(kappas)
    p_losses_sorted = sorted(p_losses)
    kappa_vmin, kappa_vmax = kappas_sorted[0], kappas_sorted[-1]

    topo_labels = []
    for (topo, pos) in topo_config:
        if topo == "annulus":
            topo_labels.append("annulus")
        elif topo == "hexa-paving":
            topo_labels.append(f"hexa\n{pos}")
        else:
            topo_labels.append(f"{topo}\n{pos}")

    def select_best_kappa(df):
        """kappa* per (topo, p_loss) for one algo"""
        best_kappa = np.full((len(topo_labels), len(p_losses_sorted)), np.nan)
        err_grid = np.full((len(topo_labels), len(p_losses_sorted)), np.nan)
        upd_grid = np.full((len(topo_labels), len(p_losses_sorted)), np.nan)
        nb_valid_grid = np.zeros((len(topo_labels), len(p_losses_sorted)))
        nb_runs_grid = np.zeros((len(topo_labels), len(p_losses_sorted)))
        has_data_grid = np.zeros((len(topo_labels), len(p_losses_sorted)), dtype=bool)
        all_tie_grid = np.zeros((len(topo_labels), len(p_losses_sorted)), dtype=bool)

        for yi, topo_label in enumerate(topo_labels):
            for xi, p_loss in enumerate(p_losses_sorted):
                cell = df[(df["topo_label"] == topo_label) & (df["p_loss"] == p_loss)].dropna(subset=["Median absolute error"])
                # skip kappas w/o valid estimate (would look optimal on updates)
                cell = cell[cell["nb_valid"] > 0]
                if cell.empty:
                    continue

                has_data_grid[yi, xi] = True

                if len(cell) == len(kappas_sorted) and \
                   np.allclose(cell["Median absolute error"], cell["Median absolute error"].iloc[0], rtol=1e-6, atol=1e-9) and \
                   np.allclose(cell["Median number of updates"], cell["Median number of updates"].iloc[0], rtol=1e-6, atol=1e-9):
                    # all kappas equal -> "All"
                    all_tie_grid[yi, xi] = True
                    continue

                rep_row = cell.sort_values(
                    by=["Median absolute error", "Median number of updates", "nb_valid"],
                    ascending=[True, True, False],
                ).iloc[0]
                best_kappa[yi, xi] = rep_row["kappa"]
                err_grid[yi, xi] = rep_row["Median absolute error"]
                upd_grid[yi, xi] = rep_row["Median number of updates"]
                nb_valid_grid[yi, xi] = rep_row["nb_valid"]
                nb_runs_grid[yi, xi] = rep_row["nb_runs"]

        return best_kappa, err_grid, upd_grid, nb_valid_grid, nb_runs_grid, has_data_grid, all_tie_grid

    fig, axs = plt.subplots(len(Ns), len(algos), figsize=(TEXT_WIDTH, MIN_FIG_HEIGHT),
                             constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.0)

    kappa_cmap_obj = plt.colormaps.get_cmap(kappa_cmap)
    kappa_norm = mcolors.Normalize(vmin=kappa_vmin, vmax=kappa_vmax)

    # (row, x, y, p, direction) per cell resolved by Error/Updates -> Holm + drawing at the end
    pending_stars = []

    for row, N in enumerate(Ns):
        # per algo: df (topo, p_loss, kappa) -> measures + per-trial error/updates for MW
        per_algo_df = {}
        per_algo_raw_error = {}
        per_algo_raw_updates = {}

        for algo in algos:
            all_data = {"topo_label": [], "p_loss": [], "kappa": [], "Median absolute error": [], "Median number of updates": [], "nb_valid": [], "nb_runs": []}
            raw_error = {}
            raw_updates = {}

            for (topo, pos), topo_label in zip(topo_config, topo_labels):
                for p_loss in p_losses_sorted:
                    for kappa in kappas_sorted:
                        sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                      (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == topo) & (df_conv["pos"] == pos)]
                        label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} {topo}-{pos}"

                        all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                        size_true = np.full_like(all_concentrations, N)
                        size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0),
                                              np.round(1 / all_concentrations).astype(int), np.nan)
                        nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                        proportion_nan = np.isnan(size_real).mean()
                        if proportion_nan == 1.0:
                            error = np.nan
                        else:
                            mask = ~np.isnan(size_real)
                            error = median_absolute_error(size_true[mask], size_real[mask])

                        exchange = np.nanmedian(all_exchanges)
                        # one value per trial (robots of a trial not indep.)
                        per_trial_size_est = np.nanmedian(size_real, axis=1)
                        per_trial_error = np.abs(N - per_trial_size_est)
                        # ran but no valid estimate -> +inf (ranked worst), missing trials stay NaN
                        per_trial_error[:nb_runs] = np.where(np.isnan(per_trial_error[:nb_runs]),
                                                             np.inf, per_trial_error[:nb_runs])
                        per_trial_updates = np.nanmedian(all_exchanges, axis=1)

                        data = {"topo_label": [topo_label], "p_loss": [p_loss], "kappa": [kappa],
                                "Median absolute error": [error], "Median number of updates": [exchange], "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                        for key in all_data:
                            all_data[key].extend(data[key])

                        raw_error[(topo_label, p_loss, kappa)] = per_trial_error
                        raw_updates[(topo_label, p_loss, kappa)] = per_trial_updates

            per_algo_df[algo] = pd.DataFrame(all_data)
            per_algo_raw_error[algo] = raw_error
            per_algo_raw_updates[algo] = raw_updates

        per_algo_grids = {algo: select_best_kappa(per_algo_df[algo]) for algo in algos}

        if compare:
            secondary_algo = algos[1]
            best_kappa = per_algo_grids[primary_algo][0]
            secondary_best_kappa = per_algo_grids[secondary_algo][0]

            def mw_test(raw_cache, topo_label, p_loss, k0, k1):
                """MW per trial primary vs secondary, None if too few trials"""
                x0 = raw_cache[primary_algo][(topo_label, p_loss, k0)]
                x1 = raw_cache[secondary_algo][(topo_label, p_loss, k1)]
                x0 = x0[~np.isnan(x0)]
                x1 = x1[~np.isnan(x1)]
                if len(x0) < 3 or len(x1) < 3:
                    return None
                _, pval = mannwhitneyu(x0, x1, alternative="two-sided")
                direction = "primary_better" if np.median(x0) < np.median(x1) else "primary_worse"
                return pval, direction

            for yi, topo_label in enumerate(topo_labels):
                for xi, p_loss in enumerate(p_losses_sorted):
                    k0, k1 = best_kappa[yi, xi], secondary_best_kappa[yi, xi]
                    if np.isnan(k0) or np.isnan(k1):
                        continue

                    # Error first, then Updates if not signif.
                    result = mw_test(per_algo_raw_error, topo_label, p_loss, k0, k1)
                    if result is None or result[0] >= alpha:
                        upd_result = mw_test(per_algo_raw_updates, topo_label, p_loss, k0, k1)
                        if upd_result is not None and upd_result[0] < alpha:
                            result = upd_result
                        elif result is None:
                            result = upd_result

                    if result is not None:
                        pending_stars.append((row, xi, yi, result[0], result[1]))

        for col, algo in enumerate(algos):
            ax = axs[row, col]
            best_kappa, err_grid, upd_grid, nb_valid_grid, nb_runs_grid, has_data_grid, all_tie_grid = per_algo_grids[algo]

            df_kappa = pd.DataFrame(best_kappa, index=topo_labels, columns=p_losses_sorted)
            df_err = pd.DataFrame(err_grid, index=topo_labels, columns=p_losses_sorted)
            df_upd = pd.DataFrame(upd_grid, index=topo_labels, columns=p_losses_sorted)
            df_valid = pd.DataFrame(nb_valid_grid, index=topo_labels, columns=p_losses_sorted)
            df_runs = pd.DataFrame(nb_runs_grid, index=topo_labels, columns=p_losses_sorted)
            df_has_data = pd.DataFrame(has_data_grid, index=topo_labels, columns=p_losses_sorted)
            df_all_tie = pd.DataFrame(all_tie_grid, index=topo_labels, columns=p_losses_sorted)

            sns.heatmap(data=df_kappa, ax=ax, cmap=kappa_cmap, vmin=kappa_vmin, vmax=kappa_vmax, cbar=False, annot=False)

            for y in range(df_kappa.shape[0]):
                for x in range(df_kappa.shape[1]):
                    if not df_has_data.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                             facecolor="lightgray", edgecolor=(0, 0, 0, 0.5))
                        ax.add_patch(rect)
                        continue

                    if df_all_tie.iloc[y, x]:
                        rect = plt.Rectangle((x, y), 1, 1, fill=True, facecolor="plum",
                                             edgecolor=(0, 0, 0, 0.3), linewidth=1)
                        ax.add_patch(rect)
                        ax.text(x + 0.5, y + 0.35, "All", ha="center", va="center",
                                fontweight="bold", fontsize=ANNOT_EMPH, color="black")
                        ax.text(x + 0.5, y + 0.70, "0", ha="center", va="center",
                            fontsize=ANNOT_EMPH, color="black", alpha=0.8)
                        continue

                    cell_kappa = df_kappa.iloc[y, x]
                    cell_color = kappa_cmap_obj(kappa_norm(cell_kappa))[:3]
                    luminance = 0.299 * cell_color[0] + 0.587 * cell_color[1] + 0.114 * cell_color[2]
                    text_color = "white" if luminance < 0.5 else "black"

                    ax.text(x + 0.5, y + 0.22, f"{cell_kappa:g}", ha="center", va="center",
                            fontweight="bold", fontsize=ANNOT_EMPH, color=text_color)
                    ax.text(x + 0.5, y + 0.50, f"Err: {fmt_value(df_err.iloc[y, x])}", ha="center", va="center",
                            fontsize=ANNOT_EMPH, color=text_color, alpha=0.8)
                    ax.text(x + 0.5, y + 0.80, f"Upd: {fmt_value(df_upd.iloc[y, x])}", ha="center", va="center",
                            fontsize=ANNOT_EMPH, color=text_color, alpha=0.7)

                    nb_valid_yx = df_valid.iloc[y, x]
                    nb_runs_yx = df_runs.iloc[y, x]
                    if nb_valid_yx < nb_runs_yx and nb_runs_yx > 0:
                        pct = int(100 * nb_valid_yx / nb_runs_yx)
                        ax.text(x + 0.85, y + 0.20, f"{pct}%", ha="center", va="center",
                                fontsize=ANNOT_EMPH_SUB, color=text_color)

            if row == 0:
                ax.set_title(ALGO_DISPLAY.get(algo, algo))
            if col == 0:
                ax.set_ylabel(f"N = {N}")
            ax.tick_params(axis='x', which='both', rotation=0, length=0, labelbottom=(row == len(Ns) - 1))
            ax.tick_params(axis='y', which='both', rotation=0, length=0, labelleft=(col == 0))

    # Holm over the whole fig, red dot on the better algo's panel
    if pending_stars:
        raw_pvals = np.array([p for (*_, p, _) in pending_stars])
        adjusted = holm_adjust(raw_pvals)
        for (row, x, y, raw_p, direction), p_adj in zip(pending_stars, adjusted):
            print(f"N={Ns[row]} {topo_labels[y]!r} p_loss={p_losses_sorted[x]}: "
                  f"{direction} raw p={raw_p:.2g} Holm p={p_adj:.2g}{'  -> dot' if p_adj < alpha else ''}")
            if p_adj < alpha:
                col = 0 if direction == "primary_better" else 1
                # heatmap rows are drawn in topo_labels order (annulus at the top)
                y_plot = y
                axs[row, col].plot(x + 0.88, y_plot + 0.5, marker="o", markersize=6, color="red",
                                    markeredgecolor="black", markeredgewidth=0.4, zorder=4)

    sm_kappa = plt.cm.ScalarMappable(cmap=kappa_cmap, norm=kappa_norm)
    cbar_kappa = fig.colorbar(sm_kappa, ax=axs, pad=0.02)
    cbar_kappa.outline.set_visible(False)
    cbar_kappa.set_ticks(kappas_sorted)
    cbar_kappa.set_ticklabels([f"{k:g}" for k in kappas_sorted])
    cbar_kappa.set_label("κ*")

    fig.suptitle("Best performing κ of each method")
    fig.supxlabel("p_loss")
    fig.savefig(figpath(f"plot_optimal_kappa_static_{'_'.join(algos)}.pdf", supmat_topo))
    plt.show()


def plot_pareto_front(Ns=[19, 169], algos=["ADA", "PS"], kappas=global_kappas, p_losses=p_losses, tr=tr, nb_trials=50, supmat_topo=False):
    """
    plot un graphe de pareto pour les meilleurs résultats (kappa*) des algos, pour chaque N
    """
    # marker = p_loss, color = kappa, 2nd algo hollow
    df_conv = load_convergence_df()
    topo_config = get_topo_config(supmat_topo)

    kappas_sorted = sorted(kappas)
    p_losses_sorted = sorted(p_losses)
    kappa_cmap = "viridis"
    kappa_cmap_obj = plt.colormaps.get_cmap(kappa_cmap)
    kappa_norm = mcolors.Normalize(vmin=kappas_sorted[0], vmax=kappas_sorted[-1])

    markers = ['o', 's', '^', 'X']
    p_loss_marker = {p: markers[i % len(markers)] for i, p in enumerate(p_losses_sorted)}

    fig, axs = plt.subplots(len(Ns), len(topo_config), figsize=(TEXT_WIDTH, 2 * MIN_FIG_HEIGHT),
                             layout="constrained", squeeze=False)

    for row, N in enumerate(Ns):
        for col, (topo, pos) in enumerate(topo_config):
            ax = axs[row, col]
            topo_label = "annulus" if topo == "annulus" else f"{topo}-{pos}"

            rows = []
            for algo in algos:
                for kappa in kappas_sorted:
                    for p_loss in p_losses_sorted:
                        sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                      (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == topo) & (df_conv["pos"] == pos)]
                        label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} {topo}-{pos}"

                        all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                        size_true = np.full_like(all_concentrations, N)
                        size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0),
                                              np.round(1 / all_concentrations).astype(int), np.nan)
                        nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                        if nb_valid == 0:
                            # no valid estimate -> skip
                            continue

                        mask = ~np.isnan(size_real)
                        error = median_absolute_error(size_true[mask], size_real[mask])
                        exchange = np.nanmedian(all_exchanges)

                        rows.append({"algo": algo, "kappa": kappa, "p_loss": p_loss, "Error": error, "Updates": exchange})

            df = pd.DataFrame(rows)
            if row == 0:
                ax.set_title(topo_label)
            if col == 0:
                ax.set_ylabel(f"N = {N}\nMedian absolute error")
            if row == len(Ns) - 1:
                ax.set_xlabel("Median number of updates")

            if df.empty:
                print(f"- No data for {algos} N={N} {topo}-{pos}")
                ax.set_axis_off()
                continue

            # per (algo, p_loss): kappa min Error & kappa min Updates
            selected = []
            for (algo, p_loss), group in df.groupby(["algo", "p_loss"]):
                best_err = group["Error"].min()
                best_upd = group["Updates"].min()
                selected.append(group[np.isclose(group["Error"], best_err, rtol=1e-6, atol=1e-9) |
                                       np.isclose(group["Updates"], best_upd, rtol=1e-6, atol=1e-9)])
            df = pd.concat(selected, ignore_index=True)

            # Pareto front (non-dominated)
            df_sorted = df.sort_values("Updates")
            front_mask = np.zeros(len(df_sorted), dtype=bool)
            best_error = np.inf
            for i, error in enumerate(df_sorted["Error"]):
                if error < best_error:
                    front_mask[i] = True
                    best_error = error
            df_front = df_sorted[front_mask]

            ax.plot(df_front["Updates"], df_front["Error"], linestyle="--", color="gray",
                    linewidth=1, zorder=1)

            for algo_i, algo in enumerate(algos):
                df_algo = df[df["algo"] == algo]
                for p_loss, marker in p_loss_marker.items():
                    df_p = df_algo[df_algo["p_loss"] == p_loss]
                    if df_p.empty:
                        continue
                    if algo_i == 0:
                        ax.scatter(df_p["Updates"], df_p["Error"], c=df_p["kappa"], cmap=kappa_cmap,
                                   norm=kappa_norm, marker=marker, s=60, edgecolor="black", linewidth=0.4, zorder=2)
                    else:
                        edge_colors = kappa_cmap_obj(kappa_norm(df_p["kappa"]))
                        ax.scatter(df_p["Updates"], df_p["Error"], facecolors="none", edgecolors=edge_colors,
                                   marker=marker, s=60, linewidth=1.5, zorder=2)

            ax.set_xscale("log")
            ax.grid(True, which="major", linestyle="--", alpha=0.5)
            ax.grid(True, which="minor", axis="x", linestyle="--", alpha=0.3)

    sm_kappa = plt.cm.ScalarMappable(cmap=kappa_cmap, norm=kappa_norm)
    cbar = fig.colorbar(sm_kappa, ax=axs, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_ticks(kappas_sorted)
    cbar.set_ticklabels([f"{k:g}" for k in kappas_sorted])
    cbar.set_label("κ")

    marker_handles = [plt.Line2D([0], [0], marker=m, linestyle="none", color="gray",
                                  markersize=8, label=f"{p:g}")
                       for p, m in p_loss_marker.items()]
    p_loss_legend = axs[0, -1].legend(handles=marker_handles, loc="upper right", frameon=False, title="p_loss")

    if len(algos) > 1:
        axs[0, -1].add_artist(p_loss_legend)  # else replaced by 2nd legend()
        algo_handles = [plt.Line2D([0], [0], marker="o", linestyle="none", markersize=8,
                                    markerfacecolor="gray" if i == 0 else "none",
                                    markeredgecolor="black" if i == 0 else "gray",
                                    markeredgewidth=0.4 if i == 0 else 1.5, label=ALGO_DISPLAY.get(algo, algo))
                         for i, algo in enumerate(algos)]
        axs[0, -1].legend(handles=algo_handles, loc="upper right", bbox_to_anchor=(1, 1 - 0.13 * (len(p_losses_sorted) + 2)),
                           frameon=False, title="algo")

    fig.suptitle(", ".join(ALGO_DISPLAY.get(a, a) for a in algos))
    fig.savefig(figpath(f"plot_pareto_front_{'_'.join(algos)}_{Ns}.pdf", supmat_topo))
    plt.show()


def plot_exchanges_vs_speed_per_kappa(N=19, algo="ADA", kappas=global_kappas, p_losses=[0.0], speeds=speeds, rhos=[0.05, 0.35, 0.8], tr=tr, nb_trials=50):
    """
    plot nb updates vs speed pour chaque kappa, un subplot pour chaque rho
    """
    df_conv = load_convergence_df()

    kappas_sorted = sorted(kappas)
    speeds_sorted = sorted(speeds)
    # spread warm hues more (bunched in turbo)
    kappa_t = np.linspace(0, 1, len(kappas_sorted)) ** 1.4
    kappa_colors = plt.cm.turbo(0.05 + 0.85 * kappa_t)
    kappa_colors = [tuple(c * 0.9 for c in rgba[:3]) for rgba in kappa_colors]

    for p_loss in p_losses:
        all_data = {"rho": [], "kappa": [], "speed": [], "Median number of updates": [], "Updates_p25": [], "Updates_p75": [],
                    "nb_valid": [], "nb_runs": []}

        for rho in rhos:
            for kappa in kappas_sorted:
                for speed in speeds_sorted:
                    sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                  (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == "mobile") &
                                  (df_conv["rho"] == rho) & (df_conv["speed"] == speed) & (df_conv["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"

                    all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                    size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0),
                                          np.round(1 / all_concentrations).astype(int), np.nan)
                    nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))

                    exchange = np.nanmedian(all_exchanges)
                    exchange_p25 = np.nanpercentile(all_exchanges, 25)
                    exchange_p75 = np.nanpercentile(all_exchanges, 75)

                    data = {"rho": [rho], "kappa": [kappa], "speed": [speed], "Median number of updates": [exchange],
                            "Updates_p25": [exchange_p25], "Updates_p75": [exchange_p75],
                            "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                    for key in all_data:
                        all_data[key].extend(data[key])

        df = pd.DataFrame(all_data)

        fig, axs = plt.subplots(1, len(rhos), figsize=(TEXT_WIDTH,MIN_FIG_HEIGHT), sharex=True, sharey=True, constrained_layout=True)
        if len(rhos) == 1:
            axs = [axs]

        for i, (rho, ax) in enumerate(zip(rhos, axs)):
            df_rho = df[df["rho"] == rho]

            for kappa, color in zip(kappas_sorted, kappa_colors):
                df_kappa = df_rho[df_rho["kappa"] == kappa].sort_values("speed")

                x = df_kappa["speed"].to_numpy()
                y = df_kappa["Median number of updates"].to_numpy()
                y_low = df_kappa["Updates_p25"].to_numpy()
                y_high = df_kappa["Updates_p75"].to_numpy()

                valid = ~np.isnan(y)
                if not np.any(valid):
                    continue

                ax.plot(x[valid], y[valid], color=color, marker="o", linewidth=2, label=f"{kappa:g}")
                ax.fill_between(x[valid], y_low[valid], y_high[valid], color=color, alpha=0.15, linewidth=0)

            ax.set_xticks(speeds_sorted, labels=[f"{s:g}" for s in speeds_sorted])
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=[1, 2, 3, 5, 7], numticks=20))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_title(f"ρ = {rho}")
            if i > 0:
                ax.tick_params(axis='y', which='both', left=False, labelleft=False)

        axs[1].set_xlabel("Speed (cm/step)")
        fig.supylabel("Nb updates per agent (median, IQR band)")
        fig.suptitle(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}, p_loss = {p_loss}")

        handles, labels = axs[-1].get_legend_handles_labels()
        fig.legend(handles, labels, title="κ", loc="outside center right")

        fig.savefig(figpath(f"plot_exchanges_vs_speed_per_kappa_N{N}_ploss{p_loss}_{algo}.pdf"))
        plt.show()


def plot_optimal_kappa_and_exchanges_vs_speed(N=19, algo="ADA", kappas=global_kappas, p_losses=[0.0],
                                               rhos=rhos, rhos_lines=[0.05, 0.35, 0.8], speeds=speeds,
                                               tr=tr, nb_trials=50):
    """
    combine plot_optimal_kappa_speed_rho (à gauche) et plot_exchanges_vs_speed_per_kappa (à droite)
    """
    kappa_cmap = "viridis"
    df_conv = load_convergence_df()

    rhos_sorted = sorted(rhos)
    speeds_sorted = sorted(speeds)
    kappas_sorted = sorted(kappas)
    kappa_vmin, kappa_vmax = kappas_sorted[0], kappas_sorted[-1]

    kappa_t = np.linspace(0, 1, len(kappas_sorted)) ** 1.4
    kappa_colors = plt.cm.turbo(0.05 + 0.85 * kappa_t)
    kappa_colors = [tuple(c * 0.9 for c in rgba[:3]) for rgba in kappa_colors]

    for p_loss in p_losses:

        # ---- left: kappa* heatmap ----
        all_data_heat = {"rho":[], "speed":[], "kappa":[], "Median number of updates":[], "nb_valid":[], "nb_runs":[]}

        for rho in rhos_sorted:
            for speed in speeds_sorted:
                for kappa in kappas_sorted:
                    sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                  (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == "mobile") &
                                  (df_conv["rho"] == rho) & (df_conv["speed"] == speed) & (df_conv["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"

                    all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                    size_real = np.where(pd.notna(all_concentrations) & (all_concentrations > 0.0),
                                          np.round(1 / all_concentrations).astype(int), np.nan)
                    nb_valid = np.count_nonzero(np.count_nonzero(~np.isnan(size_real), axis=1))
                    exchange = np.nanmedian(all_exchanges)

                    data = {"rho": [rho], "speed": [speed], "kappa": [kappa],
                            "Median number of updates": [exchange], "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                    for key in all_data_heat:
                        all_data_heat[key].extend(data[key])

        df_heat = pd.DataFrame(all_data_heat)

        # kappa* = argmin updates per (rho, speed) (tie -> median kappa)
        best_kappa = np.full((len(rhos_sorted), len(speeds_sorted)), np.nan)
        best_exchange = np.full_like(best_kappa, np.nan)
        nb_valid_grid = np.zeros_like(best_kappa)
        nb_runs_grid = np.zeros_like(best_kappa)
        has_data_grid = np.zeros_like(best_kappa, dtype=bool)
        all_tie_grid = np.zeros_like(best_kappa, dtype=bool)

        for yi, rho in enumerate(rhos_sorted):
            for xi, speed in enumerate(speeds_sorted):
                cell = df_heat[(df_heat["rho"] == rho) & (df_heat["speed"] == speed)].dropna(subset=["Median number of updates"])
                if cell.empty:
                    continue

                has_data_grid[yi, xi] = True
                min_val = cell["Median number of updates"].min()
                tied = cell[np.isclose(cell["Median number of updates"], min_val, rtol=1e-6, atol=1e-9)]
                tied_kappas = sorted(tied["kappa"].tolist())

                if len(tied_kappas) == len(kappas_sorted):
                    # all kappas equal -> "All"
                    all_tie_grid[yi, xi] = True
                    continue

                median_kappa = tied_kappas[len(tied_kappas) // 2]
                best_row = tied[tied["kappa"] == median_kappa].iloc[0]
                best_kappa[yi, xi] = median_kappa
                best_exchange[yi, xi] = best_row["Median number of updates"]
                nb_valid_grid[yi, xi] = best_row["nb_valid"]
                nb_runs_grid[yi, xi] = best_row["nb_runs"]

        df_kappa = pd.DataFrame(best_kappa, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_exchange = pd.DataFrame(best_exchange, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_valid = pd.DataFrame(nb_valid_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_runs = pd.DataFrame(nb_runs_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_has_data = pd.DataFrame(has_data_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]
        df_all_tie = pd.DataFrame(all_tie_grid, index=rhos_sorted, columns=speeds_sorted).iloc[::-1]

        # ---- right: updates vs speed per rho ----
        all_data_lines = {"rho": [], "kappa": [], "speed": [], "Median number of updates": [], "Updates_p25": [], "Updates_p75": [],
                           "nb_valid": [], "nb_runs": []}

        for rho in rhos_lines:
            for kappa in kappas_sorted:
                for speed in speeds_sorted:
                    sub = df_conv[(df_conv["algo"] == algo) & (df_conv["N"] == N) & (df_conv["kappa"] == kappa) &
                                  (df_conv["p_loss"] == p_loss) & (df_conv["topo"] == "mobile") &
                                  (df_conv["rho"] == rho) & (df_conv["speed"] == speed) & (df_conv["tr"] == tr)]
                    label = f"{algo} N={N} kappa={kappa} p_loss={p_loss} mobile rho={rho} speed={speed}"

                    all_concentrations, all_exchanges, nb_runs = convergence_matrices_from_csv(sub, N, nb_trials, label=label)

                    exchange = np.nanmedian(all_exchanges)
                    exchange_p25 = np.nanpercentile(all_exchanges, 25)
                    exchange_p75 = np.nanpercentile(all_exchanges, 75)

                    data = {"rho": [rho], "kappa": [kappa], "speed": [speed], "Median number of updates": [exchange],
                            "Updates_p25": [exchange_p25], "Updates_p75": [exchange_p75],
                            "nb_valid": [nb_valid], "nb_runs": [nb_runs]}
                    for key in all_data_lines:
                        all_data_lines[key].extend(data[key])

        df_lines = pd.DataFrame(all_data_lines)

        # ---- fig: heatmap 2/5 + line panels 3/5 ----
        fig = plt.figure(figsize=(TEXT_WIDTH, MIN_FIG_HEIGHT), constrained_layout=True)
        fig.get_layout_engine().set(wspace=0.001, w_pad=0.01)
        # empty col = space before legend
        gs = fig.add_gridspec(1, 2 + len(rhos_lines), width_ratios=[1.45] + [1]*len(rhos_lines) + [0.06])
        ax_heat = fig.add_subplot(gs[0, 0])
        line_axs = [fig.add_subplot(gs[0, 1])]
        for _ in rhos_lines[1:]:
            line_axs.append(fig.add_subplot(gs[0, 1 + len(line_axs)], sharey=line_axs[0]))

        kappa_cmap_obj = plt.colormaps.get_cmap(kappa_cmap)
        kappa_norm = mcolors.Normalize(vmin=kappa_vmin, vmax=kappa_vmax)

        sns.heatmap(data=df_kappa, ax=ax_heat, cmap=kappa_cmap, vmin=kappa_vmin, vmax=kappa_vmax, cbar=False, annot=False)

        for y in range(df_kappa.shape[0]):
            for x in range(df_kappa.shape[1]):
                if not df_has_data.iloc[y, x]:
                    rect = plt.Rectangle((x, y), 1, 1, hatch='///', linewidth=0,
                                         facecolor="lightgray", edgecolor=(0, 0, 0, 0.5))
                    ax_heat.add_patch(rect)
                    continue

                if df_all_tie.iloc[y, x]:
                    rect = plt.Rectangle((x, y), 1, 1, fill=True, facecolor="plum",
                                         edgecolor=(0, 0, 0, 0.3), linewidth=1)
                    ax_heat.add_patch(rect)
                    ax_heat.text(x + 0.5, y + 0.5, "All", ha="center", va="center",
                                 fontweight="bold", fontsize=ANNOT_MAIN, color="black")
                    continue

                cell_kappa = df_kappa.iloc[y, x]
                cell_color = kappa_cmap_obj(kappa_norm(cell_kappa))[:3]
                luminance = 0.299 * cell_color[0] + 0.587 * cell_color[1] + 0.114 * cell_color[2]
                text_color = "white" if luminance < 0.5 else "black"

                ax_heat.text(x + 0.5, y + 0.35, f"{cell_kappa:g}", ha="center", va="center",
                             fontweight="bold", fontsize=ANNOT_MAIN, color=text_color)
                ax_heat.text(x + 0.5, y + 0.70, fmt_value(df_exchange.iloc[y, x]), ha="center", va="center",
                             fontsize=ANNOT_SUB, color=text_color, alpha=0.8)

                nb_valid_yx = df_valid.iloc[y, x]
                nb_runs_yx = df_runs.iloc[y, x]
                if nb_valid_yx < nb_runs_yx and nb_runs_yx > 0:
                    pct = int(100 * nb_valid_yx / nb_runs_yx)
                    ax_heat.text(x + 0.85, y + 0.20, f"{pct}%", ha="center", va="center",
                                 fontsize=ANNOT_SUB, color=text_color)

        ax_heat.set_title("Optimal κ")
        ax_heat.set_xlabel("Speed (cm/step)")
        ax_heat.set_ylabel("ρ")
        ax_heat.tick_params(rotation=0, axis='both', which='both', length=0)

        sm_kappa = plt.cm.ScalarMappable(cmap=kappa_cmap, norm=kappa_norm)
        cbar_kappa = fig.colorbar(sm_kappa, ax=ax_heat, pad=0.02)
        cbar_kappa.outline.set_visible(False)
        cbar_kappa.set_ticks(kappas_sorted)
        cbar_kappa.set_ticklabels([f"{k:g}" for k in kappas_sorted])
        cbar_kappa.set_label("κ*")

        # categorical x (0.5 and 1 labels overlap otherwise)
        speed_to_x = {s: i for i, s in enumerate(speeds_sorted)}

        for i, (rho, ax) in enumerate(zip(rhos_lines, line_axs)):
            df_rho = df_lines[df_lines["rho"] == rho]

            for kappa, color in zip(kappas_sorted, kappa_colors):
                df_k = df_rho[df_rho["kappa"] == kappa].sort_values("speed")

                x = df_k["speed"].map(speed_to_x).to_numpy()
                y = df_k["Median number of updates"].to_numpy()
                y_low = df_k["Updates_p25"].to_numpy()
                y_high = df_k["Updates_p75"].to_numpy()

                valid = ~np.isnan(y)
                if not np.any(valid):
                    continue

                ax.plot(x[valid], y[valid], color=color, marker="o", linewidth=1.2, markersize=3, label=f"{kappa:g}")
                ax.fill_between(x[valid], y_low[valid], y_high[valid], color=color, alpha=0.15, linewidth=0)

            ax.set_xticks(range(len(speeds_sorted)), labels=[f"{s:g}" for s in speeds_sorted], rotation=60)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=[1, 2, 3, 5, 7], numticks=20))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_title(f"ρ = {rho}")
            if i > 0:
                ax.tick_params(axis='y', which='both', left=False, labelleft=False)

        line_axs[0].set_ylabel("Nb updates per agent (median, IQR band)")
        line_axs[len(line_axs)//2].set_xlabel("Speed (cm/step)")

        handles = [Line2D([0], [0], marker="o", color=color, linestyle="None", markersize=3)
                   for color in kappa_colors]
        labels = [f"{kappa:g}" for kappa in kappas_sorted]
        fig.legend(handles, labels, title="κ", loc="outside center right",
                   labelspacing=0.4, handletextpad=0.3, borderpad=0.4, handlelength=1.0)

        fig.suptitle(f"{ALGO_DISPLAY.get(algo, algo)}, N = {N}, p_loss = {p_loss}")
        fig.savefig(figpath(f"plot_performance_rho_speed_N{N}_ploss{p_loss}_{algo}.pdf"))
        plt.show()


def show_legend(supmat_topo=False):
    # hues = np.array([120,30,290])/360
    # colors = [colorsys.hls_to_rgb(hue,0.65,1) for hue in hues]
    # alpha = 1
    topo_config = get_topo_config(supmat_topo)
    palette = get_palette(topo_config)

    labels = ["annulus" if topo == "annulus" else f"hexa-{pos}" if topo == "hexa-paving" else f"{topo}-{pos}" for (topo,pos) in topo_config]
    # labels += [f"mobile-ρ = {rho}" for rho in rhos]
    colors = palette
    alpha = 0.8
    
    fig = plt.figure(figsize=(TEXT_WIDTH, 0.75))
    patches = [
        Patch(color=color, label=label)
        for label, color in zip(labels, colors)]
    fig.legend(patches, labels, loc='center', ncol=len(labels), fontsize=15)
    plt.show()

# show_legend()




if __name__ == "__main__":

    # get_all_convergence_data()  # rebuilds all_data_convergence.feather

    ##########
    #        #
    # STATIC #
    #        #
    ##########

    ###### CONVERGENCE ######
    # plot_static_convergence()


    ###### NB EXCHANGES VS KAPPA ######
    # plot_exchanges_vs_kappa_topo()


    ##### NB EXCHANGES VS N ######
    # ---- linear y,  regression on medians
    # plot_exchanges_vs_N_topo(scale="lin", kappas=[0.1,0.5,0.9], regression_on_all_data=False, mosaic=True)


    ##### OPTIMAL KAPPA IN STATIC CONFIGURATIONS ######
    # plot_optimal_kappa_topo_ploss()

    # plot_pareto_front(p_losses=[0.2])





    ##########
    #        #
    # MOBILE #
    #        #
    ##########

    # plot_mobile_convergence(algo="ADA", N=19, kappa=0.5, p_loss=0.0, speed=2.0, tr=tr, stop_timestep=400)

    # plot_dynamic_rho()
    # plot_dynamic_rho(N=169)

    # plot_dynamic_speed()

    ###### OPTIMAL KAPPA IN MOVING CONFIGURATIONS ######
    # plot_optimal_kappa_and_exchanges_vs_speed(speeds=[0.5,1,2,3,4,5,6,7], nb_trials=100)





    ##### supmat
    # plot_static_convergence(supmat_topo=True)
    # plot_exchanges_vs_kappa_topo(supmat_topo=True)
    # plot_exchanges_vs_N_topo(scale="lin", kappas=global_kappas, regression_on_all_data=False, mosaic=True, supmat_topo=True)

    # plot_heatmap_kappa_ploss(supmat_topo=True)
    # plot_heatmap_kappa_ploss(N=169, supmat_topo=True)

    # plot_heatmap_kappa_ploss(algo="PS", supmat_topo=True)
    # plot_heatmap_kappa_ploss(algo="PS", N=169, supmat_topo=True)


    # write_missing_runs_script(algo="PS")
    # write_missing_runs_script(algo="ADA", Ns=[19], include_static=False)

    pass