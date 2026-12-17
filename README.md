# Experiments on Pogobots: protocol

## Upload code on Pogobots
Information on how to compile and upload code on Pogobots can be found here: https://github.com/nekonaute/pogobot-sdk/blob/main/Readme.md#install-the-dependencies and https://github.com/nekonaute/pogobot-sdk/blob/main/Readme.md#pogosdk.

## Run experiments on Pogobots

### On static robots (annulus, hexagonal lattice)

- Upload main.c on every robot in the swarm, with the desired parameters, and DEBUG = 2
- Connect 3 robots and collect logs in a csv file, using: `make connect TTY=/dev/ttyUSBx > raw_data/filename.csv` (see existing data)
> Be careful: the first line of the csv file must be `robot_id,concentration,timestep,effective_msg`

### On moving robots

- Upload main.c on every robot in the swarm, with the desired parameters, and DEBUG = 2
- Connect an extra robot, outside of the arena (see videos), as a probe. Upload external_probe/main.c on this robot
- Collect the probe's logs in a csv file, using: `make connect TTY=/dev/ttyUSBx > raw_data/filename.csv` (see existing data)
> Be careful: the first line of the csv file must be `robot_id,concentration,timestep`


## Run simulations

Simulations of the two protocols on graphs:
- ADA: `graph-simulations/ADA/simu_ada.py`
- PS: `graph-simulations/PS/simu_ps.py`

### Requirements

`pip install numpy networkx pandas pyarrow matplotlib imageio imageio-ffmpeg`
> numba is optional: with `pip install numba` the simulation runs faster, without it the same code runs in plain Python

### Launch a simulation

- Go into the folder of the protocol (`cd graph-simulations/ADA` or `cd graph-simulations/PS`): the outputs are written relative to the current folder
- Run `python simu_ada.py <args>` (or `python simu_ps.py <args>`). Example: `python simu_ada.py 1 hexa-paving 169 0.5 center 0.0`

The two scripts take the same arguments, in the same order.
> Be careful: the arguments are positional. To set one, you must give all the ones before it (e.g. to set `speed` you must also give `rho`)

| # | Argument | Default | Description |
|---|----------|---------|-------------|
| 1 | `run_id` | `1` | Run number, appended to the output filename (use 1, 2, 3... for repetitions) |
| 2 | `topology` | `mobile` | `line`, `annulus`, `hexa-paving` or `mobile` |
| 3 | `N` | `169` | Number of robots. For `hexa-paving`, use 7, 19, 37, 61, 91, 127, 169... to get a full hexagon |
| 4 | `kappa` | `0.5` | ADA: fraction of the difference exchanged at each interaction. PS: fraction of its pair (s, w) a robot sends to the chosen neighbour |
| 5 | `spot_position` | `center` | Robot that starts with C = 1: `center` or `border` (not used for `annulus`) |
| 6 | `p_loss` | `0.0` | Probability that a message is lost |
| 7 | `stop_at_timestep` | `0` | `0`: stop when all robots have the same estimate round(1/C). Otherwise: run exactly this number of timesteps |
| 8 | `rho` | `0.2` | `mobile` only: robot density in the arena (sets the arena radius) |
| 9 | `speed` | `2.0` | `mobile` only: distance travelled per move, in cm |
| 10 | `move_every_k` | `1` | `mobile` only: robots move every k timesteps |
| 11 | `tumble_rate` | `0.1` | `mobile` only: probability of a random change of direction at each move |
| 12 | `with_seed` | `false` | `true`: use `run_id` as random seed (reproducible run) |
| 13 | `show` | `false` | `true`: display the simulation live in a window |
| 14 | `save_vid` | `true` | `true`: save a video of the simulation |

> Be careful: video saving makes the simulation slower, and it is on by default: pass `false` as 14th argument to turn it off

> PS only: without `stop_at_timestep`, the run also stops if the mass is lost through message loss (all `s` underflow): the last logged step then has C = NaN

Examples:
- Static hexagonal lattice, ADA, no video: `python simu_ada.py 1 hexa-paving 169 0.5 center 0.0 0 0.2 2.0 1 0.1 false false false`
- Mobile robots, ADA, seeded run with video: `python simu_ada.py 3 mobile 169 0.5 center 0.0 0 0.2 2.0 1 0.1 true false true`
- Annulus, PS, 10% message loss, 2000 timesteps, no video: `python simu_ps.py 1 annulus 19 0.5 center 0.1 2000 0.2 2.0 1 0.1 false false false`

### Outputs

- Data: `feather/<topology>/<filename>.feather`
- Video: `videos/<topology>/<filename>.mp4`
- The filename holds the parameters and ends with `run_id`, e.g. `mobile_169_0.5_center_rho0.2_s2.0_tr0.1_pl0.0_1.feather` (`_stop<T>` is added if `stop_at_timestep` is set, `_seed` if `with_seed` is true)
> Be careful: a run with the same parameters and the same `run_id` overwrites the previous file

The feather files have one row per robot and per logged timestep, with the columns `step,id,C,#msg_utiles` (`#msg_utiles`: number of messages the robot has used so far). A timestep is logged every `max(1, N // 19)` steps, plus the last one.
