import yaml


def get_cfgs(args):
    env_cfg = get_env_cfg(args)
    rl_cfg = get_rl_cfg()
    return env_cfg, rl_cfg

def get_env_cfg(args):
    paramsFile ="configs/"+args.params
    with open(paramsFile, "r") as file:
        env_params = yaml.safe_load(file)
    env_params['sim']['logging_level'] =  env_params['sim']['logging_level']  if args.log_level == -1 else args.log_level
    env_params['sim']['logging_level'] = 'INFO' if env_params['sim']['logging_level'] == 'None' else env_params['sim']['logging_level']
    env_params['sim']['show_viewer'] =  env_params['sim']['show_viewer']  if args.vis == -1 else args.vis
    env_params['sim']["visualize_target"] = env_params['sim']['show_viewer']

    return env_params

def get_rl_cfg():
    rl_cfg = None
    return rl_cfg

