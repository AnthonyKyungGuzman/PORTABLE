from eval import eval
from train import train
from utils import getLogger, TRAINING_STR, EVAL_STR
from params import parse_args, setup_config
import genesis as gs
import torch
import numpy as np


def main(args):

    logger = getLogger(args)

    env_cfg, rl_cfg = setup_config(args,logger)

    gs.init(seed                = env_cfg['sim']['seed'],
            precision           = env_cfg['sim']['precision'],
            debug               = env_cfg['sim']['debug'],
            logging_level       = env_cfg['sim']['logging_level'],
            backend             = gs.gpu if env_cfg['sim']['backend'] == "gpu" else gs.cpu,
            logger_verbose_time = env_cfg['sim']['logger_verbose_time']
            )
    
    if args.wandb:
        import wandb
        num_envs = rl_cfg['rl']['n_env_eval'] if args.eval else rl_cfg['rl']['n_env']
        group_str = EVAL_STR if args.eval else TRAINING_STR
        wandb.init(project="DeTOMAR", 
                   name=f"Cloth_transport",
                   group=group_str[:-2],
				   config={"num_envs":num_envs},
				   dir=env_cfg['sim']['log_dir']
				   )

    torch.manual_seed(env_cfg['sim']['seed'])
    torch.cuda.manual_seed(env_cfg['sim']['seed'])
    np.random.seed(env_cfg['sim']['seed'])

    if args.eval:
        eval(env_cfg, rl_cfg, logger)
    else:
        train(env_cfg, rl_cfg, logger)
        
    if args.wandb:
        wandb.finish()
   
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main(parse_args())
