from eval import eval
from train import train
from utils import getLogger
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
    
    torch.manual_seed(env_cfg['sim']['seed'])
    torch.cuda.manual_seed(env_cfg['sim']['seed'])
    np.random.seed(env_cfg['sim']['seed'])

    if args.eval:
        eval(env_cfg, rl_cfg, logger)
    else:
        train(env_cfg, rl_cfg, logger)
        

    
   
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main(parse_args())
