import genesis as gs
import math
import torch
import numpy as np
from env.gs_base_env import GS_BaseEnv
from types import SimpleNamespace as SN
import logging

from typing import Optional, Tuple, Dict

from lib.registry import ENVS_REGISTRY

@ENVS_REGISTRY.register("TestEnv")
class TestEnv(GS_BaseEnv):

    def __init__(self, params: SN , mode: str = 'train', logger: Optional[logging.Logger] = None):
        super().__init__(params, mode, logger)
        print("TEST ENV INIT")

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:

        print("TEST ENV STEP")
        return None, None, None, None
    
    def _configure_mode(self) -> None:
        """Adjust the training environment parameters"""
        match self.mode:
            case 'train':
                pass
            case 'eval':
                pass            
            case 'test':
                pass
            case _:
                pass

    def reset(self) -> torch.Tensor:
        """Restarts the environment and returns the state."""
        pass
    
    def _reset_idx(self, envs_idx: torch.Tensor) -> None:
        pass

    def get_env_info(self) -> Dict:
        """Returns parameters for initial logger."""
        return {
            "mode": self.mode,
            "params": self.params,
            "obs_space": str(self.observation_space.shape if hasattr(self, 'observation_space') else "N/A"),
            "action_space": str(self.action_space.shape if hasattr(self, 'action_space') else "N/A")
        }

    def close(self) -> None:
        self.logger.info(f"Closing environment : {self.__class__.__name__}")


    