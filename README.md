# PORTABLE

> Navigation and Trans**port** of Deform**able** Objects Through Reinforcement Learning


<div align="center">
  <img src="figures/DO_transport_leader_follower_scheme.png" width="20%" alt="Leader-Follower DO Transport" />
</div>

<!-- <div align="center">
  <img src="figures/square_formation.png" width="50%" alt="Leader-Follower square formation" />
</div> -->

<div align="center">
  <img src="figures/diamond_formation.png"  alt="Leader-Follower diamond formation" />
</div>


---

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
    │   ├── cloth_transport_genesis_params_follower_eval_diamond.yaml 
    │   ├── cloth_transport_genesis_params_follower_eval_square.yaml 
    │   ├── cloth_transport_genesis_params_follower_train.yaml 
    │   ├── cloth_transport_genesis_params_leader.yaml 
    │   ├── cloth_transport_rl_ppo_continuous_params_eval_diamond.yaml 
    │   ├── cloth_transport_rl_ppo_continuous_params_eval_square.yaml 
    │   ├── cloth_transport_rl_ppo_continuous_params_follower_train.yaml 
    │   ├── cloth_transport_rl_ppo_continuous_params_leader.yaml
    │   └── default/
    │          ├── genesis_params.yaml     # Genesis simulator parameters
    │          └── rl_params.yaml          # RL training parameters
    │
    ├── env/                                            # Environment definitions
    │   ├── ClothTransportContinuousActions/
    |   ├── ClothTransportContinuousActionsTest/
    |   ├── ClothTransportContinuousActionsTestDiamond/
    │   ├── gs_base_env.py                              # Base class for Genesis environments
    │   └── gs_utils.py                                 # Genesis simulator init utilities
    │
    ├── experiment/                 # Custom experiment scripts
    │   ├── Default/
    │   ├── Ctrl_&_PPO/             # Leader Training
    │   └── RL_leader_and_PPO/      # Followers training
    │
    ├── lib/
    │   ├── constants.py
    │   ├── core_utils.py
    │   ├── inspect_registry.py     # Registry inspection tool
    │   ├── registry.py
    │   ├── trackers.py
    │   └── utils.py
    │
    ├── logs/                          # Outputs, weights, and run parameters
    │     ├── 2026_03_06_114449-cloth_transport_rl_ppo_leader_rew_target_obs_smooth_nav                     # Leader weights
    │     └── 2026_03_18_202858-cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs     # Follower weights 
    │
    ├── RL/                         # RL algorithm implementations
    │   └── PPO/
    │
    ├── tests/
    ├── main.py
    ├── params.py
    ├── train.py
    └── eval.py
```

---

## Training

<div align="center">
  <img src="figures/leader_follower_training_scheme.png"  alt="Leader-Follower Training Scheme" />
</div>


The formation is trained in two steps, first the leader and then the followers.

Run training from the `src/` directory. 

Leader and Follower agents are trained using distinct, role-specific configuration files.

### Leader Training

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_ppo_single_agent_rew_target_smooth_nav \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_leader.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml \
  --use_wandb true
```

### Followers Training

To perform the training of the followers after training the leader, several steps must be performed before running the command:

1. Go to the directory `src/experiment/RL_leader_and_PPO/` and in the following files:
   - [eval_coord_layer_test_env_data.py](src/experiment/RL_leader_and_PPO/eval_coord_layer_test_env_data.py) 
   - [eval_coord_layer_test_env.py](src/experiment/RL_leader_and_PPO/eval_coord_layer_test_env.py) 
   - [eval_w_coord_layer.py](src/experiment/RL_leader_and_PPO/eval_w_coord_layer.py) 
   - [train_w_coord_layer.py](src/experiment/RL_leader_and_PPO/train_w_coord_layer.py)

  Change the following parameters that correspond to that of the leader and the leader directory.

  This lines load the leader into the simulation.

   ```bash
      args.genesis_params = "cloth_transport_genesis_params.yaml"
      args.rl_params = "cloth_transport_rl_ppo_continuous_params.yaml"
      args.checkpoint = 100
      args.weights_dir = "2026_03_06_114449-cloth_transport_rl_ppo_leader_rew_target_obs_smooth_nav"
   ```
   
Then run: 

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_follower_train.yaml \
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

To perform the evaluation using the weights shared is simple, just run the corresponding formation file (square/diamond): 

(we provide the square formation as default)

```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis true \
  --genesis_params cloth_transport_genesis_params_follower_eval_square.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_eval_square.yaml \
  --use_wandb false \
  --eval \
  --checkpoint 100 \
  --weights_dir 2026_03_18_202858-cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs
```


If you want to evaluate the formation after you trained the leader and follower by yourself, severals steps must be performed.

You must copy the following configs from the configs folder and paste them in the directory of the follower in the `configs/eval` folder:
- [cloth_transport_genesis_params_follower_eval_diamond.yaml](src/configs/cloth_transport_genesis_params_follower_eval_diamond.yaml)
- [cloth_transport_genesis_params_follower_eval_square.yaml](src/configs/cloth_transport_genesis_params_follower_eval_square.yaml) 
- [cloth_transport_rl_ppo_continuous_params_eval_diamond.yaml](src/configs/cloth_transport_rl_ppo_continuous_params_eval_diamond.yaml) 
- [cloth_transport_rl_ppo_continuous_params_eval_square.yaml](src/configs/cloth_transport_rl_ppo_continuous_params_eval_square.yaml)

To execute the desired formation just replace the name of the file in the parameters for the one of your choosing and add the directory of the followers:
- --genesis_params
- --rl_params

And run 


```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis true \
  --genesis_params [desired formation file for genesis] \
  --rl_params [desired formation file for rl params] \
  --use_wandb false \
  --eval \
  --checkpoint [load from the checkpoint you trained] \
  --weights_dir [directory of the follower weights]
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

▶ ENVIRONMENTS (3 detected):
  ID                        | TYPE         | DESCRIPTION
  -------------------------------------------------------
  ClothTransportContinuousActionsEnv | Class        | Without documentation
  ClothTransportContinuousActionsEnvTest | Class        | Without documentation
  ClothTransportContinuousActionsEnvTestDiamond | Class        | Without documentation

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


