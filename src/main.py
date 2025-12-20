from eval import eval
from train import train
from utils import initialize_system, system_config, TRAINING_STR, EVAL_STR
from params import parse_args, params_config



def main(args):

    #Function in charge of setting the logger, logging directory
    logger, paths = initialize_system(args)

    params = params_config(args, logger, paths)

    system_config(params, logger)
    
    if params.use_wandb:
        import wandb
        num_envs = params.rl_params.n_env_eval if args.eval else params.rl_params.n_env
        group_str = EVAL_STR if args.eval else TRAINING_STR
        wandb.init(project="DeTOMAR", 
                   name=f"Cloth_transport",
                   group=group_str[:-2],
				   config={"num_envs":num_envs},
				   dir=params.paths.root
				   )


    # if args.eval:
    #     eval(env_cfg, rl_cfg, logger)
    # else:
    #     train(env_cfg, rl_cfg, logger)
        
    if params.use_wandb:
        wandb.finish()
   
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main(parse_args())
