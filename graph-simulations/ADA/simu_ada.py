### ADA

import os
import numpy as np
import random
import networkx as nx
import pandas as pd
import pyarrow.feather as feather
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys


run_id = sys.argv[1] if len(sys.argv) > 1 else 1
topology = sys.argv[2] if len(sys.argv) > 2 else "mobile"   # line, annulus, hexa-paving, mobile
N = int(sys.argv[3]) if len(sys.argv) > 3 else 19
kappa = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
spot_position = sys.argv[5] if len(sys.argv) > 5 else "center"
p_loss = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
stop_at_timestep = int(sys.argv[7]) if len(sys.argv) > 7 else 0
# mobile topology params (optional)
rho = float(sys.argv[8]) if len(sys.argv) > 8 else 0.15
speed = float(sys.argv[9]) if len(sys.argv) > 9 else 2.0
move_every_k = int(sys.argv[10]) if len(sys.argv) > 10 else 1
tumble_rate = float(sys.argv[11]) if len(sys.argv) > 11 else 0.1
with_seed = sys.argv[12].lower() == "true" if len(sys.argv) > 12 else False
# display params (optional)
show = sys.argv[13].lower() == "true" if len(sys.argv) > 13 else True
save_vid = sys.argv[14].lower() == "true" if len(sys.argv) > 14 else True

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
    new_pos = np.zeros((N, 2))
    for i in range(N):
        step = speed
        d = vel[i] / speed if speed > 1e-10 else vel[i]
        for j in range(N):
            if j == i:
                continue
            diff = positions[j] - positions[i]
            proj = np.dot(diff, d)
            if proj <= 0:
                continue
            perp_sq = max(0.0, np.dot(diff, diff) - proj * proj)
            if perp_sq >= NODE_DIAMETER * NODE_DIAMETER:
                continue
            contact = proj - np.sqrt(max(0.0, NODE_DIAMETER * NODE_DIAMETER - perp_sq))
            if 0 < contact < step:
                step = contact
        new_pos[i] = positions[i] + step * d
    new_vel = vel.copy()

    # Collision + wall resolution in the same loop: wall clamping can push a node
    # into a neighbour, so both constraints must be checked together each pass.
    for _ in range(N):
        for i in range(N):
            for j in range(i + 1, N):
                diff = new_pos[i] - new_pos[j]
                dist = np.linalg.norm(diff)
                if dist < NODE_DIAMETER - 1e-6:
                    n = diff / dist if dist > 1e-10 else np.array([1.0, 0.0])
                    vi_n = np.dot(new_vel[i], n)
                    vj_n = np.dot(new_vel[j], n)
                    if vi_n < 0:
                        new_vel[i] -= vi_n * n
                    if vj_n > 0:
                        new_vel[j] -= vj_n * n
                    correction = 0.5 * (NODE_DIAMETER - dist + 1e-4) * n
                    new_pos[i] += correction
                    new_pos[j] -= correction

        for i in range(N):
            dist = np.linalg.norm(new_pos[i])
            if dist > effective_radius:
                normal = new_pos[i] / dist
                new_vel[i] -= 2 * np.dot(new_vel[i], normal) * normal
                new_pos[i] = new_pos[i] / dist * effective_radius

        # Check all constraints after both passes (wall can create new pair overlaps)
        if not any(
            np.linalg.norm(new_pos[i] - new_pos[j]) < NODE_DIAMETER - 1e-6
            for i in range(N) for j in range(i + 1, N)
        ):
            break

    # update all positions
    for i in range(N):
        positions[i] = new_pos[i]
        vnorm = np.linalg.norm(new_vel[i])
        if vnorm > 1e-10:
            directions[i] = np.arctan2(new_vel[i][1], new_vel[i][0])


def _dist_point_to_segment(p, a, b):
    ab = b - a
    len_sq = np.dot(ab, ab)
    if len_sq < 1e-10:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / len_sq, 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))


def update_graph_edges(G, positions, N):
    G.remove_edges_from(list(G.edges()))
    pos = np.array([positions[i] for i in range(N)])
    for i in range(N):
        for j in range(i + 1, N):
            if np.linalg.norm(pos[i] - pos[j]) > CONNECTION_MAX_DIST:
                continue
            # LOS check: edge blocked if any other node's body crosses the segment
            if any(
                _dist_point_to_segment(pos[k], pos[i], pos[j]) < RADIUS
                for k in range(N) if k != i and k != j
            ):
                continue
            G.add_edge(i, j)


def draw_graph_state(ax, ax_text, G, positions, values, t, arena_radius, is_mobile):
    ax.clear()
    ax.set_aspect('equal')

    if is_mobile:
        theta = np.linspace(0, 2 * np.pi, 300)
        ax.plot(arena_radius * np.cos(theta), arena_radius * np.sin(theta),
                'k--', linewidth=1, alpha=0.35)

    for u, v in G.edges():
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        ax.plot([x1, x2], [y1, y2], color='gray', linewidth=0.8, alpha=0.5)

    norm = plt.Normalize(vmin=0.0, vmax=1.0)
    cmap_fn = plt.get_cmap('turbo')
    radius = NODE_DIAMETER / 2
    for node in G.nodes():
        x, y = positions[node]
        color = cmap_fn(norm(float(values[node])))
        ax.add_patch(plt.Circle((x, y), radius, color=color, ec='black', linewidth=0.5))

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
    values = np.zeros(N)
    values[spot_id] = 1.0
    update_count = np.zeros(N, dtype=int)

    frames = []

    if show or save_vid:
        plt.ion()
        fig = plt.figure(figsize=(9, 6))
        title = f"{topology} ({spot_position}), N={N}, κ={kappa}, speed={speed}cm/step"
        if topology == "mobile":
            title += f", $\\rho$ = {rho}"
        fig.suptitle(title)
        spec = gridspec.GridSpec(1, 2, width_ratios=[4, 1])
        ax = fig.add_subplot(spec[0])
        ax_text = fig.add_subplot(spec[1])
        draw_graph_state(ax, ax_text, G, pos, values, 0, arena_radius, is_mobile)
        plt.pause(0.001)

    estimates = np.round(1 / values).astype(int)
    t = 0
    last_logged_t = -1

    all_steps = []
    ids_cpu = np.arange(N)
    while (stop_at_timestep and t < stop_at_timestep) or (not stop_at_timestep and not np.all(estimates == estimates[0])):
        used = np.full(N, False)
        node_list = list(G.nodes)
        random.shuffle(node_list)

        for i in node_list:
            if not used[i]:
                neighbors = [j for j in G.neighbors(i) if not used[j]]
                if neighbors:
                    j = random.choice(neighbors)
                    vi, vj = values[i], values[j]
                    delta = kappa * (vj - vi)
                    values[i] += delta
                    used[i] = True
                    update_count[i] += 1

                    # creating asymmetry due to packet loss
                    if np.random.random() >= p_loss:
                        values[j] -= delta
                        used[j] = True
                        update_count[j] += 1

        if t % log_every == 0:
            all_steps.append({
                "step": np.full(N, t, dtype=np.int32),
                "id": ids_cpu,
                "C": values.copy(),
                "#msg_utiles": update_count.copy()
            })
            last_logged_t = t

        estimates = np.round(1 / values).astype(int)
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
                fig.canvas.draw()
                frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                frames.append(frame[:, :, :3].copy())

    if last_logged_t != t - 1:
        all_steps.append({
            "step": np.full(N, t - 1, dtype=np.int32),
            "id": ids_cpu,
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
    os.makedirs(os.path.dirname(f"feather_cpu/{filename}.feather"), exist_ok=True)
    feather.write_feather(df, f"feather_cpu/{filename}.feather", compression="zstd")
    del df

    if show or save_vid:
        plt.ioff()
        if show:
            plt.show()

    if save_vid and frames:
        import imageio
        os.makedirs("videos", exist_ok=True)
        imageio.mimsave(f"videos/{filename}.mp4", frames, fps=20)
        print(f"video saved: videos/{filename}.mp4")


if __name__ == "__main__":
    run_graph_simulation(topology, N, kappa, spot_position, p_loss, stop_at_timestep,
                         arena_radius, speed, move_every_k, tumble_rate, with_seed, show, save_vid)
    print("done")