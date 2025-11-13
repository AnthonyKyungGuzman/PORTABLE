import argparse
from eval import eval
from train import train
from utils import getLogger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-v", "--vis", action="store_true", default=-1)
    parser.add_argument("-t", "--eval", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 
    parser.add_argument("-p", "--params",type=str, default="env.yaml")
    parser.add_argument("-pick", "--pickle_file",type=str, default="none")
    args = parser.parse_args()

    logger = getLogger(args)

    if args.eval:
        eval(args, logger)
    else:
        train(args, logger)
        

    
   
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
