import yaml
import argparse
from lib.utils import parse_bool, TRAINING_STR,  EVAL_STR, SUCCESS_STR
import os
from types import SimpleNamespace as SN
import shutil

from env.gs_utils import gs_display_settings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-t", "--eval", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 

    parser.add_argument("-g", "--genesis_log_level",type=str, default=-1) 
    parser.add_argument("-v", "--genesis_vis", type=parse_bool, default='default')
    parser.add_argument("-p", "--genesis_params",type=str, default="genesis_params.yaml")

    parser.add_argument("-rl", "--rl_params",type=str, default="rl_params.yaml")

    parser.add_argument("-ckpt", "--checkpoint", type=int, default=300) #checkpoint from which to load the weights
    parser.add_argument("--continue_training", action="store_true", default=False) #continue training from a specific checkpoint
    parser.add_argument("-w", "--use_wandb", type=parse_bool, default='true') # use wandb to see progress online
    parser.add_argument("--weights_dir", type=str, default="none") #directory of the experiment to load the weights from
                                                                   #to evaluate or continue training, must setup to evaluate

    return parser.parse_args()


def params_config(args, logger, paths):
    
    log_mode_str = EVAL_STR if args.eval else TRAINING_STR

    _params_to_root_dir(args, logger, paths, log_mode_str)

    logger.info(f"{log_mode_str} : Loading yaml param files - {args.genesis_params} and {args.rl_params}")
    
    params = _get_params(args, paths)
    
    logger.info(f"{log_mode_str}: Loaded yaml param files - {args.genesis_params} and {args.rl_params} {SUCCESS_STR} ")

    logger.info(f"{log_mode_str} : Env params - {vars(params.genesis_params)}")
    logger.info(f"{log_mode_str} : RL params - {vars(params.rl_params)}")

    return params


def _get_params(args, paths):

    params = SN()
    genesis_params_yaml = _read_yaml_file(args.eval, paths.root, args.genesis_params)
    rl_params_yaml = _read_yaml_file(args.eval, paths.root, args.rl_params)

    genesis_params_yaml = gs_display_settings(genesis_params_yaml, args.genesis_log_level, args.genesis_vis)

    params.genesis_params = dict_to_sns(genesis_params_yaml['genesis']) #SN(**genesis_params_yaml['genesis'])
    params.rl_params = dict_to_sns(rl_params_yaml['rl']) #SN(**rl_params_yaml['rl'])

    params.seed = params.genesis_params.seed
    params.paths = paths
    params.rl_params.seed = params.genesis_params.seed

    _update_params_from_args(params, args)

    return params


def dict_to_sns(data):
    """
    Recursevely converts the dictionary to SN
    """
    if isinstance(data, dict):
        # Convertimos cada valor internamente antes de crear el SN
        return SN(**{k: dict_to_sns(v) for k, v in data.items()})
    # elif isinstance(data, list):
    #     # Si hay una lista, aplicamos la conversión a cada elemento
    #     return [dict_to_sns(i) for i in data]
    else:
        return data


def _read_yaml_file(is_eval, log_dir, file_name):
    mode = "/eval/" if is_eval else "/train/"
    params_file = log_dir + "/configs/" + mode + file_name
    with open(params_file, "r") as file:
        params = yaml.safe_load(file)
    return params


def _update_params_from_args(params, args):
    sync_keys = ['eval', 'checkpoint', 'continue_training', 'use_wandb', 'weights_dir']
    for key in sync_keys:
        setattr(params, key, getattr(args, key))



def _params_to_root_dir(args, logger, paths, log_mode_str):
    #Copy the params from the configs file to the current log_directory and loads the parameters from that directory
    if not args.eval and not args.continue_training:
        logger.info(f"{log_mode_str} : Copying params to experiment directory - {paths.root} ")

        experiment_params_dir = paths.root + "/configs"
        experiment_params_train_dir = experiment_params_dir + "/train/"
        experiment_params_eval_dir = experiment_params_dir + "/eval/"

        os.makedirs(experiment_params_dir, exist_ok=True)
        os.makedirs(experiment_params_train_dir, exist_ok=True)
        os.makedirs(experiment_params_eval_dir, exist_ok=True)

        genesis_params_file = "configs/" + args.genesis_params 
        rl_params_file = "configs/" + args.rl_params

        shutil.copy(genesis_params_file, experiment_params_train_dir)
        shutil.copy(rl_params_file, experiment_params_train_dir)

        shutil.copy(genesis_params_file, experiment_params_eval_dir)
        shutil.copy(rl_params_file, experiment_params_eval_dir)

        logger.info(f"{log_mode_str} : Params to experiment directory copied {SUCCESS_STR}")
