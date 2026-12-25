# Changelog

## Projects, decks and records from the file manager

The page keeps its projects in PERD's file manager and opens files from it. The five operations and the bundle they receive are unchanged. Needs perd-worker 0.10.

- **A project is saved in the file manager.** **Save** keeps the design or the deck files, the history | prediction boundary, the field record and the prior as a state of this workflow, which gNN alone can open, and saving again adds a version. An imported deck keeps every byte.
- **A well record is production data**, PERD's shared data type. PERD converts its units to the deck's, and dates count from the start of the schedule.
- **Decks no longer open in the app directly.** `tools/to_json.py` turns a `.DATA` deck with its included files, a zipped deck tree, a `.gnn` project, a CSV record or an Eclipse summary into the JSON that **Import a deck** and **Import a record** read, on the user's own machine.
- A designed model whose boundary was removed no longer keeps the boundary of the project file it came from.

## Training on the medium CPU class

gNN declares the **medium** compute class (4 vCPU, 16 GiB, no accelerator) instead of GPU T4, and installs JAX for the CPU. The composition and the three work paths are unchanged, and a GPU is still used if its JAX plugin is installed.

- **One CPU device.** A host without an accelerator no longer splits its CPU into up to eight XLA devices. These devices shared the host's memory while all of them built the whole point-wise Gramian block of the ENGD step, so a history match of SPE1 passed 13 GiB on eight devices and was killed, while one device peaks at 4.6 GiB. One device is also the mesh shape of one T4.
- **A 4 GiB scratch disk.** perd.toml declares `disk = "4GiB"`, because an inversion of SPE-2 writes about 2 GB of simulator results and caches, past the 1 GiB that a CPU worker has without the key. The size leaves room for the app's page and a shared disk's mount within the 10 GiB that a CPU pod may hold. The persistent compilation cache is capped at 1 GiB instead of 2 GiB to fit beside them. Publishing needs a PERD release that knows the `disk` key.
- **Thread pools sized to the CPU quota.** A pod's CPU limit is a quota and not a smaller set of cores, so XLA created one thread per core of the node and was throttled for much of every scheduling period. The CPU client is now created with its pools sized to the quota, and its threads stay free to run on any core. Under a 4-CPU quota on an 8-core host, an SPE1 iteration takes 10 s instead of 14.5 s.

## The application release

gNN becomes an application: build a reservoir model, hand it to OPM Flow, and run one of three work paths on it.

- **A model builder.** Design a model in the app — grid, structural top, faults drawn on a map, inactive cells, property recipes, regions, fluids from correlations, rock–fluid functions, initial equilibrium, wells along their paths, a schedule of controls — or import any deck tree (Norne included) and edit it keyword by keyword; untouched files are written back byte for byte. Five templates start a project: three designs and the SPE1 and SPE-2 decks.
- **Check and Simulate.** OPM Flow reads the deck and reports its warnings and errors with file and line, and shows the model it built in 3-D, in seconds; a simulation streams its report steps and shows the cell states and every well's record.
- **Three work paths, no settings.** The network is the research campaign's `AUTOPILOT` composition. **History match** learns the simulator's whole history; **Match + forecast** learns it up to the model's history | prediction boundary and carries the field past it with the balances, the controls and the phase closures; **Invert** teaches a family of simulated reservoirs and inverts the field's well record for the vertical permeability and the fluid contacts, with the family's own error folded into the posterior and the result verified by one more simulator run.
- **A desktop layout.** A toolbar of project commands and jobs, an explorer of the model, tabs for each stage of the work, a status bar. Needs perd-worker 0.9.
- **Removed:** the `train` operation and its presets and network-size parameters.
