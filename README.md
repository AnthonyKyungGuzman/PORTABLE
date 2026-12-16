# PORTABLE

> Navigation and Trans**port** of Deform**able** Objects Through Reinforcement Learning


[![PORTABLE](figures/portable_thumbnail.png)](https://youtu.be/8iP1PLxwycU})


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

- [Results](#results)
- [Pretrained Models](#pretrained-models)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Comparison Experiment](#comparison-experiment)
- [MAPPO](#mappo)
- [Statistical Rigor: Multi-Seed Runs](#statistical-rigor-multi-seed-runs)
- [Registry System](#registry-system)

---

## Results

Results of the article, square cloth with 4 rovers, 1,000 evaluation episodes per approach




### Square cloth

| Metric |              MAPPO |            Leaders |     Leader-Follower |           PORTABLE |
|---------------------|--------------------|--------------------|---------------------|--------------------|
| Episodes                       |               1000 |               1000 |                1000 |               1000 |
| Number of rovers               |                  4 |                  4 |                   4 |                  4 |
| Success rate (%)               |                  0 |                  0 |                   0 |               **74.7** |
| Min robot distance (m)         | 0.4252 +/- 0.05399 | 0.3558 +/- 0.02175 |  0.3874 +/- 0.04774 | **0.4477 +/- 0.05823** |
| Max robot distance (m)         |   1.532 +/- 0.2806 |   1.455 +/- 0.1266 |    2.025 +/- 0.5354 |  **1.423 +/- 0.06087** |
| Min obstacle distance (m)      | 0.06758 +/- 0.1804 |  **0.4769 +/- 0.0615** |    0.0527 +/- 0.094 |  0.0259 +/- 0.0567 |
| Min strain                     | -0.5849 +/- 0.1158 | -0.7464 +/- 0.1065 | -0.6012 +/- 0.09376 | -0.5667 +/- 0.1014 |
| Max strain                     |    **6.292 +/- 3.707** |    6.943 +/- 2.278 |      14.39 +/- 3.37 |    9.968 +/- 5.968 |
| Strain drift (%)               |    12.12 +/- 180.7 |    27.49 +/- 137.9 |     28.03 +/- 256.4 |   **5.977 +/- 99.44** |
| Overall min robot distance (m) |             0.3506 |             0.3516 |              **0.3527** |             0.3526 |
| Overall max robot distance (m) |              3.544 |              3.897 |               4.418 |              **2.494** |
| Overall min strain             |            -0.9945 |            -0.9897 |             -0.9744 |             -0.998 |
| Overall max strain             |              38.32 |               **18.2** |               27.17 |               27.6 |
| Coordination Control rate (%)  |                  - |                  - |                   - |       43.8 +/- 3.3 |

<div align="center">
  <img src="results/comparison/square/square_heatmaps.png" alt="Mean particle strain per approach" />
</div>

### Diamond cloth

| Metric | MAPPO | Leaders | Leader-Follower | PORTABLE |
|:---|---:|---:|---:|---:|
| Trials | 1000 | 1000 | 1000 | 1000 |
| Number of rovers | 6 | 6 | 6 | 6 |
| Success rate (%) | 0 | 0 | 0 | **37.8** |
| Min robot distance (m) | 0.426 ± 0.05499 | 0.3557 ± 0.02094 | 0.3899 ± 0.04977 | **0.4463 ± 0.057** |
| Max robot distance (m) | 1.774 ± 0.3108 | 1.696 ± 0.1253 | 2.382 ± 0.6336 | **1.662 ± 0.08295** |
| Min obstacle distance (m) | 0.06698 ± 0.1733 | **0.4991 ± 0.0148** | 0.3062 ± 0.0197 | 0.244 ± 0.048 |
| Min strain | -0.5815 ± 0.1121 | **-0.7534 ± 0.107** | -0.6071 ± 0.09483 | -0.5629 ± 0.1003 |
| Max strain | **6.347 ± 3.739** | 6.936 ± 2.238 | 14.45 ± 3.315 | 9.856 ± 5.836 |
| Strain drift (%) | 5.364 ± 46.06 | 21.12 ± 78.27 | 19.12 ± 75.19 | **2.365 ± 22.63** |
| Overall min robot distance (m) | 0.3537 | 0.352 | 0.353 | **0.354** |
| Overall max robot distance (m) | 4.135 | 3.472 | 4.836 | **2.91** |
| Overall min strain | -0.9942 | -0.9897 | -0.9744 | **-0.998** |
| Overall max strain | 38.32 | **17.14** | 27.17 | 27.59 |
| Coordination Control rate (%) | - | - | - | 85.6 ± 6.5 |


<div align="center">
  <img src="results/comparison/diamond/diamond_heatmaps.png" alt="Mean particle strain per approach" />
</div>

<div align="center">
  <img src="results/training_curves/formation_returns.png" alt="Training return, mean and 95% CI over 5 seeds" />
</div>

Training return of the leader and the follower over 5 seeds (mean ± 95% CI, Student's t).

---

## Pretrained Models

The weights behind every column above are in `src/logs/pretrained/` (configs + checkpoints, ~14 MB),
so the results can be re-evaluated without retraining. Pass them with `--weights_dir pretrained/<name>`.

| Approach | Weights (`--weights_dir` / `--leader_weights_dir`) | Checkpoints | Coordination layer |
|---|---|---|---|
| PORTABLE | `pretrained/portable_follower` + `pretrained/portable_leader` | 100 + 100 | ON |
| Leader-Follower | `pretrained/follower_seed0` + `pretrained/leader_seed0` | 180 + 120 | OFF |
| Leaders | `pretrained/leader_seed0` on every rover | 100 | OFF |
| MAPPO | `pretrained/mappo` | 100 | n/a |

Exact commands retrain from scratch:
[`results/README.md`](results/README.md).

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
    |   └── MAPPO_Decentralized/    # MAPPO training, no leader (see MAPPO section)
    │
    ├── lib/
    │   ├── constants.py
    │   ├── core_utils.py
    │   ├── inspect_registry.py     # Registry inspection tool
    │   ├── registry.py
    │   ├── trackers.py
    │   └── utils.py
    │
    ├── logs/                          # Outputs, weights, and run parameters (new runs are not versioned)
    │     └── pretrained/                # Released weights + configs (see "Pretrained Models")
    │           ├── portable_leader/      # PORTABLE leader   (default leader of every follower experiment)
    │           ├── portable_follower/    # PORTABLE follower (coordination layer ON in its comparison configs)
    │           ├── leader_seed0/         # seed-0 leader     (Leaders baseline; leader of the Leader-Follower ablation)
    │           ├── follower_seed0/       # seed-0 follower   (Leader-Follower ablation, coordination layer OFF)
    │           └── mappo/                # decentralized MAPPO baseline
    │
    ├── RL/                         # RL algorithm implementations
    │   └── PPO/
    │   └── MAPPO/                  # Centralized-critic / decentralized-actor variant of PPO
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

There are two ways to run this: the original two-command workflow (leader, then a manual
hand-off, then followers), and a single `--pipeline` command that does both automatically.
Both are fully supported — pick whichever fits your workflow.

### Combined Training (`--pipeline`)

Trains the leader to completion, then immediately trains the followers against the checkpoint
the leader run just produced — one command, no manual config editing. Both runs' weights and
logs are stored under `logs/` exactly as they would be if run separately.

```bash
cd src/

python main.py \
  --pipeline \
  --exp_name cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs \
  --leader_exp_name cloth_transport_rl_ppo_single_agent_rew_target_smooth_nav \
  --leader_genesis_params cloth_transport_genesis_params_leader.yaml \
  --leader_rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_follower_train.yaml \
  --use_wandb true
```

| Argument | Description |
|---|---|
| `--pipeline` | Train the leader, then the follower, in one command |
| `--leader_exp_name` | Experiment name for the leader run (defaults to `<exp_name>_leader`) |
| `--leader_genesis_params` | Genesis config (inside `configs/`) used to train the leader |
| `--leader_rl_params` | RL config (inside `configs/`) used to train the leader |
| `--exp_name`, `--genesis_params`, `--rl_params` | Same meaning as below, but describe the **follower** |

### Leader Training (manual, two-command workflow)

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

### Followers Training (manual, two-command workflow)

Use this workflow if you are not using `--pipeline` above. To perform the training of the followers after training the leader, several steps must be performed before running the command:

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
      args.weights_dir = "pretrained/portable_leader"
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
  --weights_dir pretrained/portable_follower
```


If you want to evaluate the formation after you trained the leader and follower by yourself, you
must first copy the following configs from the configs folder and paste them in the directory of
the follower in the `configs/eval` folder:
- [cloth_transport_genesis_params_follower_eval_diamond.yaml](src/configs/cloth_transport_genesis_params_follower_eval_diamond.yaml)
- [cloth_transport_genesis_params_follower_eval_square.yaml](src/configs/cloth_transport_genesis_params_follower_eval_square.yaml) 
- [cloth_transport_rl_ppo_continuous_params_eval_diamond.yaml](src/configs/cloth_transport_rl_ppo_continuous_params_eval_diamond.yaml) 
- [cloth_transport_rl_ppo_continuous_params_eval_square.yaml](src/configs/cloth_transport_rl_ppo_continuous_params_eval_square.yaml)

To execute the desired formation just replace the name of the file in the parameters for the one of your choosing and add the directory of the followers:
- --genesis_params
- --rl_params

Then run it with your own leader and follower weights, both in one command via `--leader_weights_dir`:

```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis true \
  --genesis_params [desired formation file for genesis] \
  --rl_params [desired formation file for rl params] \
  --use_wandb false \
  --eval \
  --checkpoint [checkpoint you trained the follower to] \
  --weights_dir [directory of the follower weights] \
  --leader_checkpoint [checkpoint you trained the leader to] \
  --leader_weights_dir [directory of the leader weights] \
  --leader_genesis_params [genesis config the leader was trained with] \
  --leader_rl_params [rl config the leader was trained with]
```

`--leader_genesis_params`/`--leader_rl_params` default to this project's shared leader configs if
omitted, so you only need to pass them when evaluating a leader you trained with different ones.

<details>
<summary>Manual workflow (without --leader_weights_dir)</summary>

Before `--leader_weights_dir` existed, evaluating your own leader+follower required hand-editing
`init_rl_leader()` in each of these files to point at the leader's checkpoint:
- [eval_coord_layer_test_env_data.py](src/experiment/RL_leader_and_PPO/eval_coord_layer_test_env_data.py) 
- [eval_coord_layer_test_env.py](src/experiment/RL_leader_and_PPO/eval_coord_layer_test_env.py) 
- [eval_w_coord_layer.py](src/experiment/RL_leader_and_PPO/eval_w_coord_layer.py) 

That still works unchanged and is still the fallback whenever `--leader_weights_dir` is not passed:

```bash
   args.genesis_params = "cloth_transport_genesis_params.yaml"
   args.rl_params = "cloth_transport_rl_ppo_continuous_params.yaml"
   args.checkpoint = 100
   args.weights_dir = "pretrained/portable_leader"
```

</details>

<details>
<summary>All evaluation arguments</summary>

| Argument | Description |
|---|---|
| `--eval` | Flag to switch to evaluation mode |
| `--checkpoint` | Checkpoint step number to load (follower) |
| `--weights_dir` | Directory name inside `logs/` containing saved weights (follower) |
| `--leader_checkpoint` | Checkpoint step number to load for the leader |
| `--leader_weights_dir` | Directory name inside `logs/` containing the leader's saved weights. Set this to evaluate leader+follower in one command |
| `--leader_genesis_params` | Genesis config (inside `configs/`) the leader was trained with (defaults to this project's shared leader config) |
| `--leader_rl_params` | RL config (inside `configs/`) the leader was trained with (defaults to this project's shared leader config) |

</details>

### Algorithm Comparison (robot distances, obstacle distances, cloth strain, success rate)

`experiment/RL_leader_and_PPO/eval_comparison.py` (`RL_leader_PPOEval_Comparison` in the
registry) runs a full evaluation instance like the workflow above, but additionally records —
per episode — robot-to-robot distances, obstacle distances, and cloth strain (via the
[`ClothStrainTracker`](src/env/ClothTransportContinuousActionsTest/cloth_manager.py) added to
`ClothTransportContinuousActionsTest`/`ClothTransportContinuousActionsTestDiamond`), then
aggregates everything with `ComparisonBuffer`
(`experiment/RL_leader_and_PPO/comparison_recorder.py`) into:

- Mean min/max robot distance (m), mean ± std
- Mean min obstacle distance (m), mean ± std
- Overall (global) min/max robot distance (m)
- Success rate (%) — leader reached the goal **and** no collision occurred during the episode
- Mean min/max cloth strain, mean ± std
- Overall (global) min/max cloth strain
- Cloth strain drift: percentage change from the initial to the final strain, averaged per episode
- A trajectory plot per episode

Results are written to `<evaluation>/metrics/comparisons/<comparison_name>/`, as a JSON summary,
a `.npz` with the raw per-episode values, a plain-text report, and a LaTeX table — so several
algorithms/checkpoints can be evaluated under different `--comparison_name` values and compared
side by side afterwards.

Cloth strain tracking needs the cloth mesh itself, so use the `_comparison` genesis configs
(identical to the normal eval configs, just with `entities.cloth.visualize: True`):

```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_eval_square_comparison.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_eval_square_comparison.yaml \
  --use_wandb false \
  --eval \
  --checkpoint 100 \
  --weights_dir pretrained/portable_follower \
  --comparison_name PPO_square_baseline
```

Swap in the `_diamond_comparison` configs for the diamond formation, and use
`--leader_weights_dir`/`--leader_checkpoint`/`--leader_genesis_params`/`--leader_rl_params` as in
[Evaluation](#evaluation) above if the leader wasn't trained with this project's shared configs.

| Argument | Description |
|---|---|
| `--comparison_name` | Base name for this comparison run's output directory/files under `comparisons/`. Defaults to `--exp_name` when omitted |

---
## Comparison Experiment

Reproduces the square-cloth comparison in [Results](#results): MAPPO, Leaders, Leader-Follower and
PORTABLE, 4 rovers, 1,000 evaluation episodes each, using the weights in
[Pretrained Models](#pretrained-models). It has three steps, all run from `src/`:

1. **Evaluate** each approach (GPU + Genesis).
2. **Consolidate** each run into one `<TEST>_comparison_data.json`.
3. **Plot** the strain heat maps (and optionally the metrics table).

### 1. Evaluate the four approaches

Each command loads the model's own configs from `logs/pretrained/<model>/configs/eval/`. There,
`num_test_episodes` is 1000 and `coordinate:` (the PORTABLE coordination layer) is `True` only for
`portable_follower`. Each run writes its per-episode strain and trajectory files and its
`<TEST>_summary.json`, `_report.txt` and `_episodes.npz` to
`logs/pretrained/<model>/evaluation/`. The success rate is printed at the end of the run.

```bash
cd src/

COMMON="--eval --use_wandb false --genesis_vis false --genesis_log_level WARNING \
  --genesis_params cloth_transport_genesis_params_follower_eval_square_comparison.yaml"
PPO_RL="--rl_params cloth_transport_rl_ppo_continuous_params_eval_square_comparison.yaml"
SEED0_LEADER_CFG="--leader_genesis_params cloth_transport_genesis_params_leader.yaml \
  --leader_rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml"

# PORTABLE: leader + follower policies, coordination layer ON
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/portable_follower --checkpoint 100 \
  --leader_weights_dir pretrained/portable_leader --leader_checkpoint 100 \
  --comparison_name PPO_Leader_Follower_coord_square

# Leader-Follower ablation: leader + follower policies, coordination layer OFF
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/follower_seed0 --checkpoint 180 \
  --leader_weights_dir pretrained/leader_seed0 --leader_checkpoint 120 $SEED0_LEADER_CFG \
  --comparison_name PPO_Leader_Follower_no_coord_square

# Leaders baseline: the leader policy on every rover
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/leader_seed0 --checkpoint 100 \
  --leader_weights_dir pretrained/leader_seed0 --leader_checkpoint 100 $SEED0_LEADER_CFG \
  --comparison_name PPO_square_baseline_leaders

# MAPPO: decentralized, no leader
python main.py $COMMON \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_eval_comparison.yaml \
  --weights_dir pretrained/mappo --checkpoint 100 \
  --comparison_name MAPPO_square
```

For your own trained models, replace the `pretrained/...` folders and checkpoints with your own
runs. The configs in `src/configs/` evaluate 10 episodes; set `num_test_episodes: 1000` in the
copy stored with your run (`logs/<run>/configs/eval/`) to match the article.

### 2. Consolidate each run into `<TEST>_comparison_data.json`

```bash
python experiment/Comparison/rebuild_comparison_from_logs.py --logs-dir logs/pretrained \
  --test MAPPO_square PPO_square_baseline_leaders PPO_Leader_Follower_no_coord_square PPO_Leader_Follower_coord_square
```

Tests that already have recorded results are left untouched. The script only adds
`logs/pretrained/<model>/evaluation/metrics/comparisons/<TEST>/<TEST>_comparison_data.json`.
Without `--logs-dir`, it searches `src/logs/<run>/`.

### 3. Plot the heat maps

```bash
python experiment/Comparison/compare_approaches.py \
  --input logs/pretrained --output-dir ../results/comparison/square \
  --tests square --num-rovers 4 \
  --labels MAPPO_square=MAPPO PPO_square_baseline_leaders=Leaders \
           PPO_Leader_Follower_no_coord_square=Leader-Follower PPO_Leader_Follower_coord_square=PORTABLE \
  --rovers-id 0=L 1=L 2=L 3=L \
    PPO_Leader_Follower_no_coord_square:1=F PPO_Leader_Follower_no_coord_square:2=F PPO_Leader_Follower_no_coord_square:3=F \
    PPO_Leader_Follower_coord_square:1=F PPO_Leader_Follower_coord_square:2=F PPO_Leader_Follower_coord_square:3=F
```

This writes `square_heatmaps.{png,pdf}`: the mean particle strain of each approach on a shared
colour scale, with `L`/`F` marking the leader and follower rovers. Add `--tables` to also write
`square_table.{txt,tex}`; this overwrites any table already in the output folder.

This can be performed as well with the diamond formation, the evaluation of the 6 rovers has to be performed first and then replace the test and num rovers, as well their id for the comparison.

---
## MAPPO

[MAPPO](https://arxiv.org/abs/2103.01955) (Multi-Agent PPO) is registered alongside `PPO` under
`AGENT_REGISTRY` (`src/RL/MAPPO/`) so the two can be compared directly on the same environment
and reward functions. The only structural difference from `PPO` is **CTDE** (centralized
training, decentralized execution): the actor stays decentralized — one shared policy, seeing
only its own agent's local observation, exactly like `PPO` — but the critic becomes
**centralized**, seeing the concatenated local observations of every co-trained agent in an
environment (the "joint"/global state) when estimating values during training. Execution only
ever needs the actor, so `MAPPO` is a drop-in alternative to `PPO`: same constructor signature,
same `act`/`process_env_step`/`compute_returns`/`update`/`save`/`load` contract, no changes
needed to any experiment loop.

There are two independent ways to run it, described below: **MAPPO Followers** (a centralized
critic over the followers, trained against a separately pretrained, frozen leader — directly
comparable to `PPO` followers) and **MAPPO Decentralized** (no leader at all — one MAPPO instance
with a centralized critic over *all* agents, coordinating the whole formation peer-to-peer).

### MAPPO Followers (with a leader)

Reuses the existing `experiment/RL_leader_and_PPO/` training loop unchanged — the only difference
from the [Followers Training](#followers-training-manual-two-command-workflow) workflow above is
`algorithm: "MAPPO"` and an explicit `n_agents_group` in the RL config (the number of co-trained
followers whose local observations feed the centralized critic; see
`src/configs/cloth_transport_rl_mappo_continuous_params_follower_train.yaml`).

First train (or reuse) a leader exactly as in [Leader Training](#leader-training-manual-two-command-workflow),
then run:

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_mappo_rew_formation_neigh_leader-dist-angle-target_obs \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_mappo_continuous_params_follower_train.yaml \
  --use_wandb true
```

(or with `--pipeline`/`--leader_genesis_params`/`--leader_rl_params`, exactly like the
[Combined Training](#combined-training---pipeline) example, just swapping `--rl_params` for the
MAPPO config.)

Evaluate with `cloth_transport_rl_mappo_continuous_params_eval_square.yaml` the same way described
in [Evaluation](#evaluation) above (swap in the MAPPO eval config and `--weights_dir`).

### MAPPO Decentralized (no leader)

A separate, self-contained experiment — `experiment/MAPPO_Decentralized/` (`MAPPO_DecentralizedTrain`
/ `MAPPO_DecentralizedEval` in the registry) — that needs **no leader agent, no coordination
layer, no `--pipeline`, and no `init_rl_leader()` checkpoint**. A single `MAPPO` instance directly
controls every rover in the formation (`has_rl_leader: False`, `n_agents_group` equal to
`n_agents`), with a leaderless combination of reward terms
(`src/configs/cloth_transport_rl_mappo_continuous_params_decentralized_train.yaml`):

```yaml
reward:
  type: ["target", "neighbor_collision", "formation", "obstacles", "smooth_navigation"]
```

Each agent is rewarded for reaching its own target, avoiding neighbor/obstacle collisions, and
staying near the formation center — none of these read a leader index (unlike
`leader_distance`/`leader_angle`/`target_leader`, which are only used by the leader/follower
configs above), so the whole formation trains as one flat, peer-to-peer multi-agent problem. The
centralized critic is what lets MAPPO coordinate that formation-keeping and collision-avoidance
behavior across agents, despite each actor only ever seeing its own local observation.

Run it as a single, independent command (no leader step, comparable to
[Leader Training](#leader-training-manual-two-command-workflow) in shape):

```bash
cd src/

python main.py \
  --exp_name cloth_transport_rl_mappo_decentralized_rew_target_formation_obs \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_train.yaml \
  --use_wandb true
```

Evaluate it the same way:

```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis true \
  --genesis_params cloth_transport_genesis_params_follower_eval_square.yaml \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_eval.yaml \
  --use_wandb false \
  --eval \
  --checkpoint 100 \
  --weights_dir pretrained/mappo
```

`--n_seeds` (see [Statistical Rigor](#statistical-rigor-multi-seed-runs) below) works unchanged
with either MAPPO workflow.

#### MAPPO Decentralized comparison evaluation

`experiment/MAPPO_Decentralized/eval_comparison.py` (`MAPPO_DecentralizedEval_Comparison` in the
registry) is the MAPPO counterpart of
[the Algorithm Comparison evaluation](#algorithm-comparison-robot-distances-obstacle-distances-cloth-strain-success-rate)
above: it records the same metrics (robot/obstacle distances, cloth strain, success rate, strain
distribution/spatial-map plots, trajectory plots) so a decentralized MAPPO run can be compared
directly against the leader/follower approaches under a shared `--comparison_name`. Since
`has_rl_leader: False` means every rover is already RL-controlled directly (no leader, no
coordination layer), the loop is simpler than the leader/follower version — just
`agent.act(states)` -> `eval_env.step(actions)`, no `init_rl_leader()`/`coordinate_multi_robot`.

```bash
cd src/

python main.py \
  --genesis_log_level WARNING \
  --genesis_vis false \
  --genesis_params cloth_transport_genesis_params_follower_eval_square_comparison.yaml \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_eval_comparison.yaml \
  --use_wandb false \
  --eval \
  --checkpoint 100 \
  --weights_dir pretrained/mappo \
  --comparison_name MAPPO_decentralized_square
```

As with the leader/follower comparison, use the `_comparison` genesis config (cloth strain
tracking needs `entities.cloth.visualize: True`, which the normal eval config doesn't set) and
swap in the `_diamond_comparison` configs for the diamond formation.

---

## Statistical Rigor: Multi-Seed Runs

`--n_seeds N` repeats a run N times, once per seed, then aggregates the results into a **mean ±
95% confidence-interval band** across seeds — addressing seed sensitivity and learning-curve
variability rather than reporting a single run. It works with both `--pipeline` (training) and
`--eval` (evaluation), and with plain single-agent training too.

Seeds used are `seed_base, seed_base+1, ..., seed_base+N-1`, where `seed_base` is `--seed` if
given, otherwise whatever `genesis_params.seed` already says in the YAML.

```bash
cd src/

python main.py \
  --pipeline \
  --n_seeds 5 \
  --seed 1000 \
  --exp_name cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs \
  --leader_genesis_params cloth_transport_genesis_params_leader.yaml \
  --leader_rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_follower_train.yaml \
  --use_wandb true
```

This trains 5 full leader→follower pipelines (seeds 1000–1004), each stored under its own
`logs/<...>-<exp_name>_seed<k>/` exactly like a normal run. It then aggregates each seed's
training-time learning curve (`MEAN_CUM_REWS_*.npy`, logged periodically during training — see
`--evaluation_interval` in the RL config) into:

```
logs/<exp_name>_multiseed/
├── <base_name>_per_seed.npy    # [n_seeds, n_points] every seed's raw curve
├── <base_name>_mean.npy        # [n_points] mean return across seeds, per logged instance
├── <base_name>_ci95_half.npy   # [n_points] 95% CI half-width across seeds
├── <base_name>_seeds.npy       # [n_seeds] the exact seed values used, same row order as above
└── <base_name>.png             # mean curve with a shaded 95% CI band
```

The same flag works for evaluation — aggregating N seeds' final-return curves instead of a single
run's:

```bash
python main.py \
  --eval --n_seeds 10 --seed 2000 \
  --checkpoint 100 --weights_dir <follower_dir> \
  --leader_checkpoint 100 --leader_weights_dir <leader_dir> \
  --genesis_params cloth_transport_genesis_params_follower_eval_square.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_eval_square.yaml \
  --use_wandb false
```

The 95% CI uses Student's t distribution (not a normal approximation), which matters at the small
seed counts (5–10) typical here — a normal approximation would understate the interval.

| Argument | Description |
|---|---|
| `--n_seeds` | Number of seeds to run and aggregate (default `1` — no aggregation, single run, unchanged behavior) |
| `--seed` | Overrides `genesis_params.seed` from the YAML. With `--n_seeds`, sets `seed_base`; leave unset to start from the YAML's own seed |

`--n_seeds 1` (the default) is a no-op wrapper: `main.py` calls `--pipeline`/plain-training/`--eval`
directly, so nothing about single-seed behavior or its outputs changes.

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


## Citation
If you find our papers/code useful for your research, please cite our work as follows.
A. K. Guzman-Leguel, R. Aragüés and C. Sagüés, "PORTABLE: Navigation and Transport of Deformable Objects Through Reinforcement Learning," in IEEE Access, vol. 14, pp. 184912-184926, 2026, doi: 10.1109/ACCESS.2026.3756245.


```bash
@ARTICLE{11806596,
  author={Guzman-Leguel, Anthony K. and Aragüés, Rosario and Sagüés, Carlos},
  journal={IEEE Access}, 
  title={PORTABLE: Navigation and Transport of Deformable Objects Through Reinforcement Learning}, 
  year={2026},
  volume={14},
  number={},
  pages={184912-184926},
  keywords={Robots;Distance measurement;Strain;Modeling;Training;Protocols;Deformable objects;multi-agent systems;navigation;reinforcement learning;transport},
  doi={10.1109/ACCESS.2026.3756245}}

```

## Acknowledgements
This work was supported via projects PID2024-159279OB-I00 funded by MICIU/AEI/10.13039/501100011033 and by ERDF/EU, by project REMAIN S1/1.1/E0111 (Interreg Sudoe Programme, ERDF), via project DGA T77_26R (Gobierno de Aragón), and by SECIHTI, Mexico (grant 2020415).