<!-- # PORTABLE
Navigation and Transport of Deformable Objects Through Reinforcement Learning

# Dependencies
    genesis-world>=0.4.0
    matplotlib>=3.10.7
    numpy>=2.3.5
    rsl-rl-lib==2.2.4
    seaborn>=0.13.2
    tensorboard>=2.20.0
    torch>=2.9.1
    tqdm>=4.67.1
    wandb>=0.23.0

We provide a .toml file which contains the dependencies and can be used using UV package manager.
To use it you must have UV package manager installed (https://docs.astral.sh/uv/getting-started/installation/)
And run:
```bash
uv sync
```

# 📁 Folder structure
```bash
|-- README.md
|-- pyproject.toml         #UV library manager showing dependencies
|-- src/          
   |-- configs/
      |-- genesis_params.yaml     # Genesis simulator parameters
      |-- rl_params.yaml          # RL parameters
   |-- env/                       # Environment folder to add and create new environments
      |-- ClothTransport
      |-- gs_base_env.py          # Base class for genesis environment 
      |-- gs_utils.py             # Utils to initialize genesis simulator
   |-- experiment/                # Experiment folder to do custom scripts
      |-- Default/                 
   |-- lib/                       
      |-- constants.py            
      |-- core_utils.py
      |-- inspect_registry.py.    
      |-- registry.py
      |-- trackers.py
      |-- utils.py
   |-- logs/                      # Logs folder to store outputs, weights and parameters
   |-- RL/                        # RL folder to add any custom or any other RL algorithm
      |-- PI_PH_MARL/
      |-- SAC/
   |-- tests/
   |-- main.py
   |-- params.py
   |-- eval.py
   |-- train.py
```

# Run and train agents in environment

```bash
cd src/
python main.py --exp_name cloth_transport_rl_ppo_single_agent_rew_target_smooth_nav --genesis_log_level WARNING --genesis_vis false --genesis_params cloth_transport_genesis_params.yaml --rl_params cloth_transport_rl_ppo_continuous_params.yaml --use_wandb true
```

# Test and evaluate agents
```bash
cd src/
python main.py --exp_name cloth_transport_rl_ppo_single_agent --genesis_log_level WARNING --genesis_vis true --genesis_params cloth_transport_genesis_params.yaml --rl_params cloth_transport_rl_ppo_continuous_params.yaml --use_wandb false --eval --checkpoint 5000 --weights_dir cloth_transport_rl_ppo_single_agent-2026_02_14_211333
```

# Registry
The entire simulation framework is designed to register any experiment, environment, reinforcement learning algorithm with different parameters.

## Folder Registration
To register an experiment, environment or RL algorithm, go to the corresponding folder and create a folder with the name.
In the python file created inside of the folder import one of the following:

```bash
from lib.registry import AGENT_REGISTRY, ENVS_REGISTRY, EXPERIMENT_EVAL_REGISTRY, EXPERIMENT_TRAIN_REGISTRY
```

- AGENT_REGISTRY -> Registry for RL algorithms
- ENVS_REGISTRY  -> Registry for genesis environments
- EXPERIMENT_EVAL_REGISTRY -> Registry for evaluation of RL algorithms
- EXPERIMENT_TRAIN_REGISTRY -> Registry for training RL algorithms

Once the import is performed add the following decorator to the main function of the experiment, or the class you will register. An example is provided below:

```bash
from lib.registry import AGENT_REGISTRY

@AGENT_REGISTRY.register("SAC")
class SAC():
```

## Registry Inspection
Given that it is hard to keep track of how many RL algorithms, environments and experiments are in the structure. We have provided an easier way to see what has been added by running the following command:

```bash
cd src/
python -m lib.inspect_registry
```
An output similar to the one below should appear:

```bash
============================================================
                    STATIC SYSTEM AUDIT                     
============================================================

▶ AGENTS (1 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  PPO                       | Class        | This implementation borrows co..

▶ ENVIRONMENTS (2 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  ClothTransportContinuousActionsEnv | Class        | Without documentation
  ClothTransportContinuousActionsEnvTest | Class        | Without documentation

▶ EXPERIMENT_EVALUATION (5 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  Ctrl_PPOEval              | Function     | Without documentation
  DefaultEval               | Function     | Without documentation
  RL_leader_PPOEval_Coord_layer_TestEnv | Function     | Without documentation
  RL_leader_PPOEval_Coord_layer_TestEnv_DataCollection | Function     | Without documentation
  RL_leader_PPOEval_w_Coord_layer | Function     | Without documentation

▶ EXPERIMENT_TRAINING (3 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  Ctrl_PPOTrain             | Function     | Without documentation
  DefaultTrain              | Function     | Without documentation
  RL_leader_PPOTrain_w_CoordLayer | Function     | Without documentation

============================================================
                 STATE: READY FOR EXECUTION                 
============================================================
```


 -->


# PORTABLE

> Navigation and Trans**port** of Deform**able** Objects Through Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Genesis](https://img.shields.io/badge/Genesis_World-0.4.0+-00C7B7?style=flat-square)
![WandB](https://img.shields.io/badge/Weights_&_Biases-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Table of Contents

- [Dependencies](#dependencies)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Registry System](#registry-system)

---

## Dependencies

| Package | Version |
|---|---|
| `genesis-world` | `>= 0.4.0` |
| `torch` | `>= 2.9.1` |
| `rsl-rl-lib` | `== 2.2.4` |
| `numpy` | `>= 2.3.5` |
| `wandb` | `>= 0.23.0` |
| `tensorboard` | `>= 2.20.0` |
| `matplotlib` | `>= 3.10.7` |
| `seaborn` | `>= 0.13.2` |
| `tqdm` | `>= 4.67.1` |

---

## Installation

This project uses the [UV](https://docs.astral.sh/uv/getting-started/installation/) package manager. A `pyproject.toml` file with all dependencies is provided.

**1. Install UV**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Clone the repository**

```bash
git clone <repo-url>
cd portable
```

**3. Install dependencies**

```bash
uv sync
```

---

## Project Structure

```
.
├── README.md
├── pyproject.toml              # UV dependency manager
└── src/
    ├── configs/
    │   ├── genesis_params.yaml     # Genesis simulator parameters
    │   └── rl_params.yaml          # RL training parameters
    │
    ├── env/                        # Environment definitions
    │   ├── ClothTransport/
    │   ├── gs_base_env.py          # Base class for Genesis environments
    │   └── gs_utils.py             # Genesis simulator init utilities
    │
    ├── experiment/                 # Custom experiment scripts
    │   └── Default/
    │
    ├── lib/
    │   ├── constants.py
    │   ├── core_utils.py
    │   ├── inspect_registry.py     # Registry inspection tool
    │   ├── registry.py
    │   ├── trackers.py
    │   └── utils.py
    │
    ├── logs/                       # Outputs, weights, and run parameters
    │
    ├── RL/                         # RL algorithm implementations
    │   ├── PI_PH_MARL/
    │   └── SAC/
    │
    ├── tests/
    ├── main.py
    ├── params.py
    ├── train.py
    └── eval.py
```

---

## Training

Run training from the `src/` directory:

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_ppo_single_agent_rew_target_smooth_nav \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params.yaml \
  --use_wandb true
```

<details>
<summary>All training arguments</summary>

| Argument | Description |
|---|---|
| `--exp_name` | Experiment name (used for logging and checkpointing) |
| `--genesis_params` | Path to Genesis simulator config (inside `configs/`) |
| `--rl_params` | Path to RL algorithm config (inside `configs/`) |
| `--genesis_vis` | Enable/disable visual rendering (`true` / `false`) |
| `--genesis_log_level` | Genesis log verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `--use_wandb` | Enable Weights & Biases logging (`true` / `false`) |

</details>

---

## Evaluation

Load a checkpoint and run evaluation with visualization enabled:

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_ppo_single_agent \
  --genesis_log_level WARNING \
  --genesis_vis true \
  --genesis_params cloth_transport_genesis_params.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params.yaml \
  --use_wandb false \
  --eval \
  --checkpoint 5000 \
  --weights_dir cloth_transport_rl_ppo_single_agent-2026_02_14_211333
```

<details>
<summary>All evaluation arguments</summary>

| Argument | Description |
|---|---|
| `--eval` | Flag to switch to evaluation mode |
| `--checkpoint` | Checkpoint step number to load |
| `--weights_dir` | Directory name inside `logs/` containing saved weights |

</details>

---

## Registry System

The framework uses a **registry pattern** to automatically discover and load environments, RL algorithms, and experiment scripts. Adding a new component requires three steps.

### Registering a component

**Step 1 — Create a folder** inside the appropriate directory:

| Component type | Directory |
|---|---|
| RL algorithm | `src/RL/` |
| Environment | `src/env/` |
| Experiment | `src/experiment/` |

**Step 2 — Import the registry** in your Python file:

```python
from lib.registry import AGENT_REGISTRY, ENVS_REGISTRY, EXPERIMENT_EVAL_REGISTRY, EXPERIMENT_TRAIN_REGISTRY
```

**Step 3 — Decorate your class or function:**

```python
from lib.registry import AGENT_REGISTRY

@AGENT_REGISTRY.register("SAC")
class SAC:
    ...
```

### Available registries

| Registry | Use for |
|---|---|
| `AGENT_REGISTRY` | RL algorithm classes |
| `ENVS_REGISTRY` | Genesis environment classes |
| `EXPERIMENT_TRAIN_REGISTRY` | Training experiment functions |
| `EXPERIMENT_EVAL_REGISTRY` | Evaluation experiment functions |

### Inspecting registered components

To list all registered agents, environments, and experiments:

```bash
cd src/
python -m lib.inspect_registry
```

Example output:

```
============================================================
                    STATIC SYSTEM AUDIT
============================================================

▶ AGENTS (1 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  PPO                       | Class        | This implementation borrows co..

▶ ENVIRONMENTS (2 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  ClothTransportContinuousActionsEnv     | Class  | Without documentation
  ClothTransportContinuousActionsEnvTest | Class  | Without documentation

▶ EXPERIMENT_EVALUATION (5 detected):
  ...

▶ EXPERIMENT_TRAINING (3 detected):
  ...

============================================================
                 STATE: READY FOR EXECUTION
============================================================
```