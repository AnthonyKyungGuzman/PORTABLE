# PORTABLE
Navigation and Transport of Deformable Objects Through Reinforcement Learning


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
