## GitHub Copilot / AI Agent instructions for DeTOMAR

This file gives concise, repository-specific guidance so an AI coding agent can be productive immediately.

High-level summary
- Project: Deformation and Transport of Deformable Objects via physics-informed multi-agent RL (DeTOMAR).
- Core pieces: a Genesis-based physics simulator integration (imported as `genesis as gs`), vectorized multi-environment wrapper (`src/env/env.py`), a SAC agent implementation under `PI_PH_MARL/SAC.py`, and top-level runners in `src/train.py` and `src/eval.py`.

Quick run examples (from repo conventions)
- Train with defaults: `python src/main.py` (by default runs training).
- Run evaluation: `python src/main.py -t` or `python src/main.py --eval`.
- Pass custom configs: `python src/main.py -p <env_yaml> -rl <rl_yaml>` (configs live in `configs/`).
- Use a checkpoint for evaluation: pass `-ckpt <num>` or set `rl_cfg['args'].checkpoint`.

Key config and entry points
- Configs: `configs/` (e.g. `env.yaml`, `pimarl.yaml`/`pimarl_eval.yaml`) — these control simulation, environment, and RL hyperparameters.
- Main entry: `src/main.py` — parses args (`src/params.py`), sets up `genesis` and seeds, then delegates to `train.train()` or `eval.eval()`.
- Training loop: `src/train.py` — constructs `ClothTransportEnv`, `PI_PH_MARL.SAC`, then runs agent.tick()/act()/update() and periodic `evaluate()` and `agent.save()`.
- Evaluation: `src/eval.py` — loads `SAC` (actor-only), loads checkpoint via flag, runs multiple episodes, writes trajectory visualizations and `.npy` results.

Important patterns and conventions (do not assume standard gym semantics)
- Genesis integration: modules import `genesis as gs`. Use `gs.init(...)` before creating scenes (see `src/main.py`). `gs.device` is used as the computation device; many tensors use custom dtypes `gs.tc_float`, `gs.tc_int`.
- Vectorized env: `ClothTransportEnv` is vectorized across `num_envs` (set in RL config). Many buffers are shaped `(num_envs, num_tracers, ...)` and code expects batched operations.
- Agents and actions: actions are batched (shape aligns with `num_envs`) and scaled by `rl_cfg['rl']['action_scaling']` in `env.step()`.
- Custom types: code relies on `gs.device` and `gs.tc_float`/`gs.tc_int`. When creating tensors, prefer these to ensure compatibility with simulation/device settings.
- Recording and visualization: cameras and trajectory recorder are optional and controlled through config flags (`env_cfg['sim']['show_viewer']`, `entities.camera.record`). Recorded videos saved to `env_cfg['sim']['log_dir']`.

Where to look for behavior and side-effects
- `src/env/env.py` — environment implementation, obstacle/goal sampling, reward shaping, collision checks, state construction. This file contains many heuristics: obstacle placement loops, distance masks, and reward composition.
- `env/clothManager.py` and `env/tracerManager.py` — implement cloth mechanics and robot/tracer abstractions; they manage the per-tracer state expected by the environment.
- `PI_PH_MARL/SAC.py` — the RL algorithm. Inspect for checkpoint naming, save/load conventions, and learning hyperparameters.

Testing / Dev workflows
- There are no formal unit tests in the repo. Quick interactive checks:
  - Run a short training with small `n_env` and small `total_frames` in `configs/pimarl.yaml` to smoke test pipeline.
  - Run evaluation (`--eval`) with `-p`/`-rl` pointing to small test configs.
- Logging & artifacts: `env_cfg['sim']['log_dir']` and `rl_cfg['rl']['log_dir']` are where checkpoints, evaluation `.npy` files and saved plots live.

Common pitfalls discovered in code (explicitly detectable patterns)
- Randomized placement loops may fail to place obstacles/goals after many attempts — code logs warnings; don't silently assume full placement.
- Distances/angles: many distances are normalized or compared to thresholds from config (`reward_cfg['distances']`). When changing reward logic also update the config.
- Device/dtype mismatch: always construct tensors with `device=gs.device` and `dtype=gs.tc_float`/`tc_int` where other code expects them.

Examples (referencing real files)
- To inspect episode reset logic and obstacle placement, open `src/env/env.py::_resample_obstacles` and `_resample_target`.
- To see training scheduling and logging, open `src/train.py` — `agent.tick()`, `agent.act()`, `agent.update()` are the central calls; evaluation is performed by `evaluate()` inside `train.py` and by `src/eval.py`.

If you need to modify behavior
- For simulation-level changes (timestep, precision): update `configs/env.yaml` and note that `gs.init(...)` in `src/main.py` consumes these values.
- For network/agent changes: modify `PI_PH_MARL/SAC.py` and follow how `train.py` constructs and uses the agent.

When creating PRs or edits
- Keep changes small and test by running a short training with `total_frames` small and `n_env=1` to confirm no device/type errors.
- Prefer non-disruptive edits to `env/` functions — these are tightly coupled with config-driven shapes.

If anything above is wrong or incomplete, please update this file or leave a short PR note describing what should be added.
