import yaml
import pickle
import argparse
from utils import parse_bool
import os
from types import SimpleNamespace as SN

from env.gs_utils import gs_display_settings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-t", "--eval", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 

    parser.add_argument("-l", "--genesis_log_level",type=str, default=-1) 
    parser.add_argument("-v", "--genesis_vis", type=parse_bool, default='default')
    parser.add_argument("-p", "--genesis_params",type=str, default="genesis_params.yaml")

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
        params = get_params(args)
        pickle.dump([env_cfg, rl_cfg], open(f"{args.log_dir}/{mode_str}_cfgs.pkl", "wb"),)
        logger.info(f"{log_mode_str}: Loaded yaml param file \U00002705 - {args.params} ")

    env_cfg['genesis']['log_dir'] = args.log_dir
    rl_cfg['rl']['log_dir'] = args.log_dir
    rl_cfg['rl']['eval_dir'] = rl_cfg['rl']['log_dir'] + "/eval"
    os.makedirs(rl_cfg['rl']['eval_dir'],exist_ok=True)

    logger.info(f"{log_mode_str} : Env params - {env_cfg}")
    logger.info(f"{log_mode_str} : RL params - {rl_cfg}")

    return env_cfg, rl_cfg


def get_params(args):
    params = SN()
    genesis_params_yaml = read_yaml_file(args.genesis_params)
    rl_params_yaml = read_yaml_file(args.rl_params)

    genesis_params_yaml = gs_display_settings(genesis_params_yaml, args.genesis_log_level, args.genesis_vis)

    params.genesis_params = SN(**genesis_params_yaml['genesis'])
    params.rl_params = SN(**rl_params_yaml['rl'])

    params.seed = params.genesis_params.seed

    update_params_from_args(params, args)

    return params



def read_yaml_file(file_name):
    params_file ="configs/"+file_name
    with open(params_file, "r") as file:
        params = yaml.safe_load(file)
    return params


def update_params_from_args(params, args):
    sync_keys = ['eval', 'checkpoint', 'continue_training', 'wandb', 'weights_dir']
    for key in sync_keys:
        setattr(params, key, getattr(args, key))
