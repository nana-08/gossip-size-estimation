# Experiments on Pogobots: protocol

## Upload code on Pogobots
How to upload a code on a robot? TODO (wiki)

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
