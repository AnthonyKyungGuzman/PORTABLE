import argparse
from eval import eval
from train import train
from utils import getLogger
from params import setup_config
import genesis as gs

parser = argparse.ArgumentParser()
parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
parser.add_argument("-v", "--vis", action="store_true", default=-1)
parser.add_argument("-t", "--eval", action="store_true", default=False)
parser.add_argument("-l", "--log_level",type=str, default=-1) 
parser.add_argument("-p", "--params",type=str, default="env.yaml")
parser.add_argument("-pick", "--pickle_file",type=str, default="none")

def main():
    args = parser.parse_args()

    logger = getLogger(args)

    env_cfg, rl_cfg = setup_config(args,logger)

    gs.init(seed                = env_cfg['sim']['seed'],
            precision           = env_cfg['sim']['precision'],
            debug               = env_cfg['sim']['debug'],
            logging_level       = env_cfg['sim']['logging_level'],
            backend             = gs.gpu if env_cfg['sim']['backend'] == "gpu" else gs.cpu,
            logger_verbose_time = env_cfg['sim']['logger_verbose_time']
        )


    if args.eval:
        eval(env_cfg, rl_cfg, logger)
    else:
        train(env_cfg, rl_cfg, logger)
        

    
   
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
