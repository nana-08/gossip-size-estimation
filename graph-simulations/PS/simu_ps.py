# Tuning Pairwise Gossip for Robot Swarm Self-Counting
# Loona Macabre, Nicolas Lobato-Dauzier, Anthony J. Genot, Leo Cazenille, Nathanaël Aubert-Kato, Nicolas Bredeche

# Implementation of PS on graphs.



import os
import numpy as np
import random
import networkx as nx
import pandas as pd
import pyarrow.feather as feather
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection, PatchCollection
import sys

try:
    from numba import njit
except ImportError:  # numba missing: same code, run as plain Python (slower)
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f


run_id = sys.argv[1] if len(sys.argv) > 1 else 1
topology = sys.argv[2] if len(sys.argv) > 2 else "mobile"   # line, annulus, hexa-paving, mobile
N = int(sys.argv[3]) if len(sys.argv) > 3 else 169
kappa = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
spot_position = sys.argv[5] if len(sys.argv) > 5 else "center"  # center, border
p_loss = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
stop_at_timestep = int(sys.argv[7]) if len(sys.argv) > 7 else 0
# mobile topology params (optional)
rho = float(sys.argv[8]) if len(sys.argv) > 8 else 0.2
speed = float(sys.argv[9]) if len(sys.argv) > 9 else 2.0
move_every_k = int(sys.argv[10]) if len(sys.argv) > 10 else 1
tumble_rate = float(sys.argv[11]) if len(sys.argv) > 11 else 0.1
with_seed = sys.argv[12].lower() == "true" if len(sys.argv) > 12 else False
# display params (optional)
show = sys.argv[13].lower() == "true" if len(sys.argv) > 13 else False
save_vid = sys.argv[14].lower() == "true" if len(sys.argv) > 14 else True

if not show:
    plt.switch_backend("Agg")  # offscreen rendering: no window when only saving the video

NODE_DIAMETER = 5.3  # cm
CONNECTION_MAX_DIST = NODE_DIAMETER + 8.0  # 5 + 8 = 13 cm
RADIUS = NODE_DIAMETER / 2

robot_surface = np.pi*RADIUS*RADIUS
arena_radius = np.sqrt((N*robot_surface)/(np.pi*rho))


def get_new_filename(base):
    filename = f"{base[:-2]}_{run_id}"
    return filename

def create_line_graph(N, spot_position, spacing_cm=3.0):
    G = nx.Graph()
    positions = {}

    for i in range(N):
        x = i * (NODE_DIAMETER+spacing_cm)
        y = 0.0
        positions[i] = np.array([x, y])
        G.add_node(i)

    if spot_position=="center":
        spot_id = int(N/2)
    else:
        spot_id = 0

    return G, positions, spot_id

def create_ring_graph(N, spacing_cm=3.0):
    G = nx.Graph()
    positions = {}

    for i in range(N):
        angle = 2 * np.pi * i / N
        peri = N * (NODE_DIAMETER + spacing_cm)
        R = peri/(2*np.pi)
        x = np.cos(angle)*R
        y = np.sin(angle)*R
        positions[i] = np.array([x, y])
        G.add_node(i)
    
    return G, positions, 0

def create_hexa_graph(N, spot_position, spacing_cm=3.0):
    G = nx.Graph()
    positions = {}

    # Center node
    positions[0] = np.array([0.0, 0.0])
    G.add_node(0)
    node_id = 1
    layer = 1

    # Directions for hexagonal grid (60° increments)
    directions = [np.array([np.cos(np.pi/3 * i), np.sin(np.pi/3 * i)]) for i in range(6)]

    while node_id < N:
        # For each layer, there are 6 sides
        for side in range(6):
            dir1 = directions[side]
            dir2 = directions[(side + 1) % 6]
            # Place nodes along this side
            for step in range(layer):
                if node_id >= N:
                    break
                pos = (dir1 * (layer - step) + dir2 * step) * (NODE_DIAMETER + spacing_cm)
                positions[node_id] = pos
                G.add_node(node_id)
                node_id += 1
        layer += 1

    if spot_position=="center":
        spot_id = 0
    else:
        spot_id = N-1   # N-1 th node has to be on the border

    return G, positions, spot_id

def create_mobile_graph(N, arena_radius, spot_position, seed=None):
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    effective_radius = arena_radius - RADIUS

    # Random initial placement (overlaps allowed)
    r = effective_radius * np.sqrt(rng.random(N))
    theta = rng.uniform(0, 2 * np.pi, N)
    pos = np.column_stack([r * np.cos(theta), r * np.sin(theta)])

    # Iterative separation: push overlapping pairs apart, then clamp to arena
    for _ in range(10_000):
        any_overlap = False
        for i in range(N):
            for j in range(i + 1, N):
                diff = pos[i] - pos[j]
                dist = np.linalg.norm(diff)
                if dist < NODE_DIAMETER - 1e-6:
                    any_overlap = True
                    if dist < 1e-10:
                        angle = rng.uniform(0, 2 * np.pi)
                        n = np.array([np.cos(angle), np.sin(angle)])
                    else:
                        n = diff / dist
                    correction = 0.5 * (NODE_DIAMETER - dist + 1e-4) * n
                    pos[i] += correction
                    pos[j] -= correction
        for i in range(N):
            d = np.linalg.norm(pos[i])
            if d > effective_radius:
                pos[i] *= effective_radius / d
        if not any_overlap:
            break
    else:
        overlapping = [
            (i, j) for i in range(N) for j in range(i + 1, N)
            if np.linalg.norm(pos[i] - pos[j]) < NODE_DIAMETER - 1e-3
        ]
        if overlapping:
            raise RuntimeError(
                f"Could not separate all nodes for N={N} at this density after 10 000 iterations. "
                f"Try a lower density."
            )

    positions = {i: pos[i] for i in range(N)}
    for i in range(N):
        G.add_node(i)

    if spot_position == "center":
        spot_id = min(range(N), key=lambda i: np.linalg.norm(positions[i]))
    else:
        spot_id = max(range(N), key=lambda i: np.linalg.norm(positions[i]))

    return G, positions, spot_id


def move_nodes(positions, directions, arena_radius, speed, tumble_rate):
    # run and tumble with collisions and wall reflection
    # tumble_rate=1.0 is equivalent to brownian motion

    N = len(positions)
    effective_radius = arena_radius - RADIUS

    # tumble: randomly reset direction with probability tumble_rate
    tumble = np.random.random(N) < tumble_rate
    directions[tumble] = np.random.uniform(0, 2 * np.pi, int(tumble.sum()))

    # new positions: clamp each displacement to the free space in that direction
    # so a node surrounded on all sides can't create large overlaps regardless of speed
    vel = speed * np.column_stack([np.cos(directions), np.sin(directions)])
    d = vel / speed if speed > 1e-10 else vel
    P = np.array([positions[i] for i in range(N)])

    # for each node i, distance it can travel along d[i] before touching node j (all pairs at once)
    D_SQ = NODE_DIAMETER * NODE_DIAMETER
    diff = P[None, :, :] - P[:, None, :]                       # diff[i, j] = P[j] - P[i]
    proj = diff[..., 0] * d[:, 0:1] + diff[..., 1] * d[:, 1:2]
    perp_sq = np.maximum(0.0, (diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]) - proj * proj)
    contact = proj - np.sqrt(np.maximum(0.0, D_SQ - perp_sq))
    blocking = (proj > 0) & (perp_sq < D_SQ) & (contact > 0)
    np.fill_diagonal(blocking, False)
    step = np.minimum(speed, np.where(blocking, contact, np.inf).min(axis=1))
    new_pos = P + step[:, None] * d
    new_vel = vel.copy()

    # Collision + wall resolution (sequential, order-dependent: compiled with numba)
    _resolve_collisions(new_pos, new_vel, NODE_DIAMETER, effective_radius)

    # update all positions
    for i in range(N):
        positions[i] = new_pos[i]
        vnorm = np.linalg.norm(new_vel[i])
        if vnorm > 1e-10:
            directions[i] = np.arctan2(new_vel[i][1], new_vel[i][0])


@njit(cache=True)
def _resolve_collisions(new_pos, new_vel, diameter, effective_radius):
    # Collision + wall resolution in the same loop: wall clamping can push a node
    # into a neighbour, so both constraints must be checked together each pass.
    # Pairs are corrected one after the other (each correction moves nodes before the next pair):
    # kept as a sequential loop, compiled by numba.
    N = new_pos.shape[0]
    for _ in range(N):
        for i in range(N):
            for j in range(i + 1, N):
                dx = new_pos[i, 0] - new_pos[j, 0]
                dy = new_pos[i, 1] - new_pos[j, 1]
                dist = np.sqrt(dx * dx + dy * dy)
                if dist < diameter - 1e-6:
                    if dist > 1e-10:
                        nx_, ny_ = dx / dist, dy / dist
                    else:
                        nx_, ny_ = 1.0, 0.0
                    vi_n = new_vel[i, 0] * nx_ + new_vel[i, 1] * ny_
                    vj_n = new_vel[j, 0] * nx_ + new_vel[j, 1] * ny_
                    if vi_n < 0:
                        new_vel[i, 0] -= vi_n * nx_
                        new_vel[i, 1] -= vi_n * ny_
                    if vj_n > 0:
                        new_vel[j, 0] -= vj_n * nx_
                        new_vel[j, 1] -= vj_n * ny_
                    c = 0.5 * (diameter - dist + 1e-4)
                    cx, cy = c * nx_, c * ny_
                    new_pos[i, 0] += cx
                    new_pos[i, 1] += cy
                    new_pos[j, 0] -= cx
                    new_pos[j, 1] -= cy

        for i in range(N):
            px, py = new_pos[i, 0], new_pos[i, 1]
            dist = np.sqrt(px * px + py * py)
            if dist > effective_radius:
                ux, uy = px / dist, py / dist
                vn2 = 2 * (new_vel[i, 0] * ux + new_vel[i, 1] * uy)
                new_vel[i, 0] -= vn2 * ux
                new_vel[i, 1] -= vn2 * uy
                new_pos[i, 0] = px / dist * effective_radius
                new_pos[i, 1] = py / dist * effective_radius

        # Check all constraints after both passes (wall can create new pair overlaps)
        overlap = False
        for i in range(N):
            for j in range(i + 1, N):
                dx = new_pos[i, 0] - new_pos[j, 0]
                dy = new_pos[i, 1] - new_pos[j, 1]
                if np.sqrt(dx * dx + dy * dy) < diameter - 1e-6:
                    overlap = True
                    break
            if overlap:
                break
        if not overlap:
            break


def update_graph_edges(G, positions, N):
    G.remove_edges_from(list(G.edges()))
    pos = np.array([positions[i] for i in range(N)])

    # candidate pairs (i < j, in the same order as a double loop) within communication range
    I, J = np.triu_indices(N, k=1)
    dx = pos[I, 0] - pos[J, 0]
    dy = pos[I, 1] - pos[J, 1]
    close = ~(np.sqrt(dx * dx + dy * dy) > CONNECTION_MAX_DIST)
    I, J = I[close], J[close]

    # LOS check: edge blocked if any other node's body crosses the segment [pos[i], pos[j]]
    a = pos[I]                                    # (P, 2)
    ab = pos[J] - a                               # (P, 2)
    len_sq = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    ap = pos[None, :, :] - a[:, None, :]          # (P, N, 2): p - a for every node p
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.clip((ap[..., 0] * ab[:, 0:1] + ap[..., 1] * ab[:, 1:2]) / len_sq[:, None], 0.0, 1.0)
    qx = pos[None, :, 0] - (a[:, 0:1] + t * ab[:, 0:1])
    qy = pos[None, :, 1] - (a[:, 1:2] + t * ab[:, 1:2])
    dist = np.sqrt(qx * qx + qy * qy)
    degenerate = len_sq < 1e-10
    if degenerate.any():
        dist[degenerate] = np.sqrt(ap[degenerate, :, 0] ** 2 + ap[degenerate, :, 1] ** 2)
    ks = np.arange(N)
    dist[(ks[None, :] == I[:, None]) | (ks[None, :] == J[:, None])] = np.inf  # k != i and k != j
    blocked = (dist < RADIUS).any(axis=1)

    G.add_edges_from(zip(I[~blocked].tolist(), J[~blocked].tolist()))


def robot_led_color(concentration):
    # Same mapping as set_rgb_colors_gradient() in diffusion_handshaking/v3/main.c:
    # blue (0) -> cyan -> green -> yellow -> orange -> red, on a log10(1 + 50c) scale.
    c = min(max(concentration, 0.0), 1.0)
    v = np.log10(1.0 + 50.0 * c)
    if v < 0.2:     # blue -> cyan
        return (0.0, v / 0.2, 1.0)
    if v < 0.4:     # cyan -> green
        return (0.0, 1.0, 1.0 - (v - 0.2) / 0.2)
    if v < 0.6:     # green -> yellow
        return ((v - 0.4) / 0.2, 1.0, 0.0)
    if v < 0.8:     # yellow -> orange
        return (1.0, 1.0 - (v - 0.6) / 0.2, 0.0)
    return (1.0, 0.0, 0.0)  # red


def grab_frame(fig):
    fig.canvas.draw()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    return frame[:, :, :3].copy()


def draw_graph_state(ax, ax_text, G, positions, values, t, arena_radius, is_mobile):
    ax.clear()
    ax.set_aspect('equal')

    if is_mobile:
        theta = np.linspace(0, 2 * np.pi, 300)
        ax.plot(arena_radius * np.cos(theta), arena_radius * np.sin(theta),
                'k--', linewidth=1, alpha=0.35)

    # one collection for all edges and one for all robots: same look as drawing them one by one, much faster
    segments = [(positions[u], positions[v]) for u, v in G.edges()]
    ax.add_collection(LineCollection(segments, colors='gray', linewidths=0.8, alpha=0.5, zorder=2))

    radius = NODE_DIAMETER / 2
    nodes = list(G.nodes())
    circles = [plt.Circle(positions[node], radius) for node in nodes]
    colors = [robot_led_color(float(values[node])) for node in nodes]
    ax.add_collection(PatchCollection(circles, facecolors=colors, edgecolors='black', linewidths=0.5, zorder=1))

    if is_mobile:
        margin = NODE_DIAMETER * 1.5
        ax.set_xlim(-arena_radius - margin, arena_radius + margin)
        ax.set_ylim(-arena_radius - margin, arena_radius + margin)
    else:
        xs = [positions[i][0] for i in G.nodes()]
        ys = [positions[i][1] for i in G.nodes()]
        margin = NODE_DIAMETER * 2
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)

    ax.set_title(f"Step {t}", fontsize=11)
    ax.axis('off')

    active = values > 0
    estimates_valid = np.round(1.0 / values[active]).astype(int) if active.any() else np.array([])
    ax_text.clear()
    ax_text.axis('off')
    text = (
        f"Step: {t}\n\n"
        f"C min: {values.min():.4f}\n"
        f"C max: {values.max():.4f}\n"
        f"C std: {values.std():.6f}\n\n"
        f"Est. min: {estimates_valid.min() if len(estimates_valid) else '—'}\n"
        f"Est. max: {estimates_valid.max() if len(estimates_valid) else '—'}\n\n"
        f"Edges: {G.number_of_edges()}"
    )
    ax_text.text(0.05, 0.95, text, ha='left', va='top', fontsize=10,
                 transform=ax_text.transAxes,
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'))


def create_graph(topology, N, spot_position, arena_radius=50.0, seed=None):
    if topology == "line":
        G, positions, spot_id = create_line_graph(N, spot_position)
    elif topology == "annulus":
        G, positions, spot_id = create_ring_graph(N)
    elif topology == "hexa-paving":
        G, positions, spot_id = create_hexa_graph(N, spot_position)
    elif topology == "mobile":
        G, positions, spot_id = create_mobile_graph(N, arena_radius, spot_position, seed)
    else:
        raise ValueError(f"Unknown topology: {topology!r}")

    if topology == "mobile":
        update_graph_edges(G, positions, N)
    else:
        for i in range(N):
            for j in range(i + 1, N):
                if np.linalg.norm(positions[i] - positions[j]) <= CONNECTION_MAX_DIST:
                    G.add_edge(i, j)

    return G, positions, spot_id


def run_graph_simulation(topology="line", N=19, kappa=0.5, spot_position="center", p_loss=0, stop_at_timestep=0,
                         arena_radius=50.0, speed=2.0, move_every_k=1, tumble_rate=0.1, with_seed="False", show=False, save_vid=False,
                         log_every=0):

    is_mobile = (topology == "mobile")

    if is_mobile:
        filepath = f"{topology}/{topology}_{N}_{kappa}_{spot_position}_rho{rho}_s{speed}_tr{tumble_rate}_pl{p_loss}"
    else:
        filepath = f"{topology}/{topology}_{N}_{kappa}_{spot_position}_pl{p_loss}"
    if stop_at_timestep:
        filepath += f"_stop{stop_at_timestep}"
    filepath += "_1"
    filename = get_new_filename(filepath)

    if log_every == 0:
        log_every = max(1, N // 19)

    if with_seed:
        seed = int(run_id)
        random.seed(seed)
        np.random.seed(seed)
    else:
        seed=None
    G, pos, spot_id = create_graph(topology, N, spot_position, arena_radius=arena_radius, seed=seed)
    directions = np.random.uniform(0, 2 * np.pi, N) if is_mobile else None
    s = np.zeros(N)
    s[spot_id] = 1.0
    w = np.ones(N)
    values = s / w
    update_count = np.zeros(N, dtype=int)

    writer = None
    if save_vid:
        import imageio
        video_path = f"videos/{filename}{'_seed' if with_seed else ''}.mp4"
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        writer = imageio.get_writer(video_path, fps=20)  # frames are written one by one: constant memory

    if show or save_vid:
        if show:
            plt.ion()
        fig = plt.figure(figsize=(9, 6))
        title = f"PS — {topology} ({spot_position}), N={N}, κ={kappa}, speed={speed}cm/step"
        if topology == "mobile":
            title += f", $\\rho$ = {rho}"
        fig.suptitle(title)
        spec = gridspec.GridSpec(1, 2, width_ratios=[4, 1])
        ax = fig.add_subplot(spec[0])
        ax_text = fig.add_subplot(spec[1])
        draw_graph_state(ax, ax_text, G, pos, values, 0, arena_radius, is_mobile)
        if show:
            plt.pause(0.001)
        if save_vid:
            writer.append_data(grab_frame(fig))  # initial state (step 0): only the spot robot is at 1

    estimates = np.round(1 / values).astype(int)
    t = 0
    last_logged_t = -1
    collapsed = False

    all_steps = []
    ids = np.arange(N)
    while not np.isnan(values).all() and (
        (stop_at_timestep and t < stop_at_timestep) or
        (not stop_at_timestep and (not np.all(estimates == estimates[0]) or s.max() < 1e-100))
    ):
        s_received = np.zeros(N)
        w_received = np.zeros(N)

        node_list = list(G.nodes)
        random.shuffle(node_list)

        for i in node_list:
            neighbors = list(G.neighbors(i))
            if neighbors:
                j = random.choice(neighbors)
                update_count[i] += 1
                # message lost with probability p_loss: the sender still keeps only (1 - kappa) of its pair
                if np.random.random() >= p_loss:
                    s_received[j] += s[i] * kappa
                    w_received[j] += w[i] * kappa
                s[i] = s[i] * (1 - kappa)
                w[i] = w[i] * (1 - kappa)

        s += s_received
        w += w_received
        values = s / w
        estimates = np.round(1 / values).astype(int)

        # mass lost through packet loss: s underflows, the run stops with C = NaN
        if s.max() < 1e-300:
            all_steps.append({
                "step": np.full(N, t, dtype=np.int32),
                "id": ids,
                "C": np.full(N, np.nan),
                "#msg_utiles": update_count.copy()
            })
            last_logged_t = t
            collapsed = True
            break

        if t % log_every == 0:
            all_steps.append({
                "step": np.full(N, t, dtype=np.int32),
                "id": ids,
                "C": values.copy(),
                "#msg_utiles": update_count.copy()
            })
            last_logged_t = t

        t += 1

        if is_mobile and t % move_every_k == 0:
            move_nodes(pos, directions, arena_radius, speed, tumble_rate)
            update_graph_edges(G, pos, N)

        if show or save_vid:
            draw_graph_state(ax, ax_text, G, pos, values, t, arena_radius, is_mobile)
            if show:
                plt.pause(0.001)
                if not plt.fignum_exists(fig.number):
                    break
            if save_vid:
                writer.append_data(grab_frame(fig))

    if not collapsed and last_logged_t != t - 1:
        all_steps.append({
            "step": np.full(N, t - 1, dtype=np.int32),
            "id": ids,
            "C": values.copy(),
            "#msg_utiles": update_count.copy()
        })

    df = pd.DataFrame({
        "step": np.concatenate([d["step"] for d in all_steps]),
        "id": np.concatenate([d["id"] for d in all_steps]),
        "C": np.concatenate([d["C"] for d in all_steps]),
        "#msg_utiles": np.concatenate([d["#msg_utiles"] for d in all_steps])
    })
    if with_seed:
        filename+="_seed"
    os.makedirs(os.path.dirname(f"feather/{filename}.feather"), exist_ok=True)
    feather.write_feather(df, f"feather/{filename}.feather", compression="zstd")
    del df

    if show:
        plt.ioff()
        plt.show()

    if writer is not None:
        writer.close()
        print(f"video saved: {video_path}")


if __name__ == "__main__":
    run_graph_simulation(topology, N, kappa, spot_position, p_loss, stop_at_timestep,
                         arena_radius, speed, move_every_k, tumble_rate, with_seed, show, save_vid)
    print("done")
