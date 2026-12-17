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
- Run `python simu_ada.py <args>` (or `python simu_ps.py <args>`). Example: `python simu_ada.py 1 hexa 169 0.5 center 0.0`

The two scripts take the same arguments, in the same order.
> Be careful: the arguments are positional. To set one, you must give all the ones before it (e.g. to set `speed` you must also give `rho`)

| # | Argument | Default | Description |
|---|----------|---------|-------------|
| 1 | `run_id` | `1` | Run number, appended to the output filename (use 1, 2, 3... for repetitions) |
| 2 | `topology` | `annulus` (ADA), `mobile` (PS) | `line`, `annulus`, `hexa` or `mobile` |
| 3 | `N` | `169` | Number of robots. For `hexa`, use 7, 19, 37, 61, 91, 127, 169... to get a full hexagon |
| 4 | `kappa` | `0.9` (ADA), `0.5` (PS) | ADA: fraction of the difference exchanged at each interaction. PS: fraction of its pair (s, w) a robot sends to the chosen neighbour |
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
- Static hexagonal lattice, ADA, no video: `python simu_ada.py 1 hexa 169 0.5 center 0.0 0 0.2 2.0 1 0.1 false false false`
- Mobile robots, ADA, seeded run with video: `python simu_ada.py 3 mobile 169 0.5 center 0.0 0 0.2 2.0 1 0.1 true false true`
- Annulus, PS, 10% message loss, 2000 timesteps, no video: `python simu_ps.py 1 annulus 19 0.5 center 0.1 2000 0.2 2.0 1 0.1 false false false`

### Launch a batch of simulations

`run_batch.py` (in `ADA/` and `PS/`) asks the parameters one by one and runs all their combinations. Static topologies only (line, annulus, hexagonal).

- Go into the folder of the protocol (`cd graph-simulations/ADA` or `cd graph-simulations/PS`)
- Run `python run_batch.py` and answer the questions:
  - `batch (1/0)`: `1` for a batch, `0` for a single run
  - `Topology`: `0` line, `1` annulus, `2` hexagonal
  - `N`, `kappa`, `p_loss`
  - `Initial spot position`: `0` center, `1` border
  - `Stop at timestep` (ADA only): `0` to stop at convergence. PS batches always run until convergence
  - batch: `nb repet`, the number of runs for each combination
  - single run: `Show simulation (1/0)` and `Save video (1/0)`
- In batch mode, give several values separated by spaces: every combination is run `nb repet` times. In single-run mode, only the first value is used
- In batch mode there is no display and no video, and one `-` is printed per finished run. The annulus + border combinations are skipped
- The repetitions are numbered `run_id` = 1, 2, ..., `nb repet` (unseeded runs)
> Be careful: relaunching a batch with the same parameters overwrites the files of the previous one
- Outputs: same as for a single simulation (see below)

Example (ADA, hexagonal lattice, N = 19, 37 and 61, kappa = 0.5 and 0.9, 10 repetitions, so 60 runs):
```
batch (1/0) ? 1
Topology (0 = Line / 1 = Annulus / 2 = Hexagonal): 2
N = 19 37 61
kappa = 0.5 0.9
Probability of packet loss (p_loss) = 0.0
Initial spot position (0 center/1 border) = 0
Stop at timestep (if 0, stop when convergence): 0
nb repet = 10
```
> The answers can also be piped, to relaunch the same batch without typing: `printf '1\n2\n19 37 61\n0.5 0.9\n0.0\n0\n0\n10\n' | python run_batch.py`

### Outputs

- Data: `feather/<topology>/<filename>.feather`
- Video: `videos/<topology>/<filename>.mp4`
- The filename holds the parameters and ends with `run_id`, e.g. `mobile_169_0.5_center_rho0.2_s2.0_tr0.1_pl0.0_1.feather` (`_stop<T>` is added if `stop_at_timestep` is set, `_seed` if `with_seed` is true)
> Be careful: a run with the same parameters and the same `run_id` overwrites the previous file

The feather files have one row per robot and per logged timestep, with the columns `step,id,C,#msg_utiles` (`#msg_utiles`: number of messages the robot has used so far). A timestep is logged every `max(1, N // 19)` steps, plus the last one.
