import yaml
import pickle
import argparse
from utils import parse_bool
import os

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-v", "--vis", type=parse_bool, default='default')
    parser.add_argument("-t", "--eval", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 
    parser.add_argument("-p", "--params",type=str, default="env.yaml")
    parser.add_argument("-rl", "--rl_params",type=str, default="pimarl.yaml")
    parser.add_argument("-ckpt", "--checkpoint", type=int, default=300) #checkpoint from which to load the weights
    parser.add_argument("--continue_training", action="store_true", default=False) #continue training from a specific checkpoint
    parser.add_argument("-w", "--wandb", type=parse_bool, default='true') # use wandb to see progress online
    parser.add_argument("-pick", "--pickle_file",type=str, default="none") #input the folder name where the pickle file is located
    parser.add_argument("--weights_dir", type=str, default="none") #directory to load weights from

    return parser.parse_args()


def setup_config(args, logger):
    
    log_mode_str = "Eval \U0001F575" if args.eval else "Training \U0001F3CB"
    mode_str = "eval" if args.eval else "train"

    if args.pickle_file != "none":
        logger.info(f"{log_mode_str} : Loading pickle file - {args.pickle_file} ")
        env_cfg, rl_cfg = pickle.load(open(f"logs/{args.pickle_file}/{mode_str}_cfgs.pkl", "rb"))
        logger.info( f"{log_mode_str} : Loaded pickle file \U00002705 - {args.pickle_file} ")
    else:
        logger.info(f"{log_mode_str} : Loading yaml param file - {args.params} ")
        env_cfg, rl_cfg = get_cfgs(args)
        pickle.dump([env_cfg, rl_cfg], open(f"{args.log_dir}/{mode_str}_cfgs.pkl", "wb"),)
        logger.info(f"{log_mode_str}: Loaded yaml param file \U00002705 - {args.params} ")

    env_cfg['sim']['log_dir'] = args.log_dir
    rl_cfg['rl']['log_dir'] = args.log_dir
    rl_cfg['rl']['eval_dir'] = rl_cfg['rl']['log_dir'] + "/eval"
    os.makedirs(rl_cfg['rl']['eval_dir'],exist_ok=True)

    logger.info(f"{log_mode_str} : Env params - {env_cfg}")
    logger.info(f"{log_mode_str} : RL params - {rl_cfg}")

    return env_cfg, rl_cfg


def get_cfgs(args):
    env_cfg = get_env_cfg(args)
    rl_cfg = get_rl_cfg(args)
    rl_cfg["rl"]["seed"] = env_cfg["sim"]["seed"]
    env_cfg["args"] = args
    rl_cfg["args"] = args
    return env_cfg, rl_cfg

def get_env_cfg(args):
    paramsFile ="configs/"+args.params
    with open(paramsFile, "r") as file:
        env_params = yaml.safe_load(file)
    env_params['sim']['logging_level'] =  env_params['sim']['logging_level']  if args.log_level == -1 else args.log_level
    env_params['sim']['logging_level'] = 'INFO' if env_params['sim']['logging_level'] == 'None' else env_params['sim']['logging_level']
    env_params['sim']['show_viewer'] =  env_params['sim']['show_viewer']  if args.vis == -1 else args.vis

    return env_params

def get_rl_cfg(args):
    paramsFile ="configs/"+args.rl_params
    with open(paramsFile, "r") as file:
        rl_cfg = yaml.safe_load(file)
    return rl_cfg

