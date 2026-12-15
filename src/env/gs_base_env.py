from abc import ABC, abstractmethod
import logging
from types import SimpleNamespace as SN
import torch 
from typing import Optional, Tuple, Dict

class GS_BaseEnv(ABC):
    """
    Base class for Genesis Environments
    """

    def __init__(self, params: SN, mode: str = 'train', logger: Optional[logging.Logger] = None):
        self.params = params
        self.mode = mode
        self.logger = logging.getLogger(__name__) if logger == None else logger
        self.device = params.device
        
        self._configure_mode()

    @abstractmethod
    def _configure_mode(self) -> None:
        """Adjust the training environment parameters"""
        match self.mode:
            case 'train':
                raise NotImplementedError
            case 'eval':
                raise NotImplementedError
            case 'test':
                raise NotImplementedError
            case _:
                raise NotImplementedError
            
    @abstractmethod
    def reset(self) -> torch.Tensor:
        """Restarts the environment and returns the state."""
        raise NotImplementedError

    @abstractmethod
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, SN]:
        """Executes the action y returns (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError
    
    @abstractmethod
    def _reset_idx(self, envs_idx: torch.Tensor) -> None:
        raise NotImplementedError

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