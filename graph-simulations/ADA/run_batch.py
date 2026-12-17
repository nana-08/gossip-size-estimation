import matplotlib
default_backend = matplotlib.get_backend()  # saved before import: simu_ada switches to Agg

import simu_ada
from simu_ada import run_graph_simulation
import matplotlib.pyplot as plt


topo_names = ["line", "annulus", "hexa"]
spot_position_names = ["center", "border"]

# ----------- USER INTERFACE -------------
batch = int(input("batch (1/0) ? "))
print("Parameters -- if more than one (batch), separate with spaces")

topoindstr = input("Topology (0 = Line / 1 = Annulus / 2 = Hexagonal): ")
lsttopoind = list(map(int, topoindstr.split()))
Nstr = input("N = ")
lstN = list(map(int, Nstr.split()))
kappastr = input("kappa = ")
lstkappa = list(map(float, kappastr.split()))
p_plstr = input("Probability of packet loss (p_loss) = ")
lstp_pl = list(map(float, p_plstr.split()))
spot_posstr = input("Initial spot position (0 center/1 border) = ")
lstspot_pos = list(map(int, spot_posstr.split()))
stop_at_timestep = int(input("Stop at timestep (if 0, stop when convergence): "))

if batch:
    nb_repet = int(input("nb repet = "))

    for spot_pos in lstspot_pos:
        spot_position = spot_position_names[spot_pos]
        for topoind in lsttopoind:
            topology = topo_names[topoind]
            if topology == "annulus" and spot_position == "border":
                continue
            for p_loss in lstp_pl:
                for kappa in lstkappa:
                    for N in lstN:
                        for i in range(nb_repet):
                            simu_ada.run_id = i + 1  # read by get_new_filename: 1 file per repet
                            print("-", end="", flush=True)
                            run_graph_simulation(
                                topology=topology,
                                N=N,
                                kappa=kappa,
                                spot_position=spot_position,
                                p_loss=p_loss,
                                stop_at_timestep=stop_at_timestep,
                                with_seed=False,
                                show=False,
                                save_vid=False)
                        print("")
    print(" Batch over")
else:
    N = lstN[0]
    kappa = lstkappa[0]
    topology = topo_names[lsttopoind[0]]
    p_loss = lstp_pl[0]
    spot_position = spot_position_names[lstspot_pos[0]]

    show = int(input("Show simulation (1/0) ? "))
    save_vid = int(input("Save video (1/0) ? "))
    if show:
        plt.switch_backend(default_backend)  # back to a GUI backend

    run_graph_simulation(
        topology=topology,
        N=N,
        kappa=kappa,
        spot_position=spot_position,
        p_loss=p_loss,
        stop_at_timestep=stop_at_timestep,
        with_seed=False,
        show=show,
        save_vid=save_vid,
    )
