# PORTABLE results

This folder contains the evaluation results and training curves released with PORTABLE. 
Re-running the evaluations or the training needs the full setup in the main [README](../README.md#installation).

```
results/
├── comparison/                 
│   ├── square/                       # square cloth, 4 rovers, 1,000 evaluation episodes per approach
│   │   square_heatmaps.{png,pdf}
│   │   square_table.{txt,tex}
│   ├── diamond/                      # square cloth, 6 rovers, 1,000 evaluation episodes per approach
│   │   diamond_heatmaps.{png,pdf}
│   │   diamond_table.{txt,tex}
├── training_curves/
│   ├── formation_returns.{png,pdf}
│   └── SOURCES.txt                    which training run (and seed) each curve comes from
```

## Comparison 

| Approach | Description |
|---|---|
| MAPPO | Decentralized MAPPO, no leader (centralized critic, decentralized actors) | 
| Leaders | The leader policy applied to every rover | 
| Leader-Follower | Leader + follower policies, coordination layer **off** (ablation) | 
| PORTABLE | Leader + follower policies, coordination layer **on** | 



## Reproducing

All commands are run from `src/`.

### 1. Re-run the evaluations with the released weights (GPU + Genesis)

The weights used for each column are in `src/logs/pretrained/` (see the main README, *Pretrained
Models*). Each run evaluates 1,000 episodes. It writes `<TEST>_summary.json`, `_report.txt`,
`_table.tex`, `_episodes.npz` and strain plots to
`src/logs/pretrained/<model>/evaluation/metrics/comparisons/<TEST>/`, which you can compare with
the matching folder here.

The coordination layer is selected by `coordinate:` in the RL config stored with each model
(`pretrained/portable_follower`: `True`; all others: `False`).

```bash
COMMON="--eval --use_wandb false --genesis_vis false --genesis_log_level WARNING \
  --genesis_params cloth_transport_genesis_params_follower_eval_square_comparison.yaml"
PPO_RL="--rl_params cloth_transport_rl_ppo_continuous_params_eval_square_comparison.yaml"
SEED0_LEADER_CFG="--leader_genesis_params cloth_transport_genesis_params_leader.yaml \
  --leader_rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml"

# PORTABLE (coordination layer ON)
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/portable_follower --checkpoint 100 \
  --leader_weights_dir pretrained/portable_leader --leader_checkpoint 100 \
  --comparison_name PPO_Leader_Follower_coord_square

# Leader-Follower ablation (coordination layer OFF)
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/follower_seed0 --checkpoint 180 \
  --leader_weights_dir pretrained/leader_seed0 --leader_checkpoint 120 $SEED0_LEADER_CFG \
  --comparison_name PPO_Leader_Follower_no_coord_square

# Leaders baseline (leader policy on every rover)
python main.py $COMMON $PPO_RL \
  --weights_dir pretrained/leader_seed0 --checkpoint 100 \
  --leader_weights_dir pretrained/leader_seed0 --leader_checkpoint 100 $SEED0_LEADER_CFG \
  --comparison_name PPO_square_baseline_leaders

# MAPPO (decentralized, no leader)
python main.py $COMMON \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_eval_comparison.yaml \
  --weights_dir pretrained/mappo --checkpoint 100 \
  --comparison_name MAPPO_square
```

### 2. Retrain from scratch

The training curves come from 5 leader→follower pipelines with seeds 993064–993068:

```bash
python main.py --pipeline --n_seeds 5 --seed 993064 \
  --exp_name cloth_transport_rl_ppo_rew_formation_neigh_leader-dist-angle-target_obs \
  --leader_genesis_params cloth_transport_genesis_params_leader.yaml \
  --leader_rl_params cloth_transport_rl_ppo_continuous_params_leader.yaml \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_ppo_continuous_params_follower_train.yaml \
  --genesis_log_level WARNING --genesis_vis false --use_wandb false
```

Each seed's leader and follower are written to `src/logs/<timestamp>-<exp_name>_seed<k>[_leader]/`.


MAPPO baseline:

```bash
python main.py \
  --exp_name cloth_transport_rl_mappo_decentralized_rew_target_formation_obs \
  --genesis_params cloth_transport_genesis_params_follower_train.yaml \
  --rl_params cloth_transport_rl_mappo_continuous_params_decentralized_train.yaml \
  --genesis_log_level WARNING --genesis_vis false --use_wandb false
```

To evaluate a model you trained yourself, copy the `*_comparison.yaml` configs from `src/configs/`
into its `configs/eval/` folder. Set `coordinate: True` in the RL config for PORTABLE, and
`num_test_episodes: 1000` to match the article.
