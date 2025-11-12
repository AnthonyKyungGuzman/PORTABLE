import argparse
import os
import genesis as gs
import pickle
import datetime
import shutil
from params import get_cfgs
from env.env import ClothTransportEnv



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="cloth_transport")
    parser.add_argument("-v", "--vis", action="store_true", default=-1)
    parser.add_argument("-t", "--test", action="store_true", default=False)
    parser.add_argument("-l", "--log_level",type=str, default=-1) 
    args = parser.parse_args()
  
    if args.test:
        env_cfg, train_cfg = pickle.load(open(f"logs/{args.exp_name}/cfgs.pkl", "rb"))
    else:
        log_dir = f"logs/{args.exp_name}-{datetime.datetime.now().strftime('%Y_%m_%d_%H%M%S')}"
        env_cfg, train_cfg = get_cfgs(args)
        # train_cfg = get_train_cfg(args.exp_name, args.max_iterations)

        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
        pickle.dump([env_cfg, train_cfg], open(f"{log_dir}/cfgs.pkl", "wb"),)
        env_cfg['sim']['log_dir'] = log_dir

        

    env = ClothTransportEnv(env_cfg=env_cfg,
                            show_viewer=env_cfg['sim']['show_viewer'])
    
    env.start_recording()
    
    for i in range(350):
        env.step()

    env.stop_recording()
    # runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    # runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
