
from lib.registry import AGENT_REGISTRY

@AGENT_REGISTRY.register("SAC")
class SAC():
    def __init__(self, params, logger):
        self.params = params
        print("DUMMY SAC CLASS INIT")

        #if eval or continue_training #load weights and setup to device


    def get_nets(self):
        #should return a list of nets used in the algorithm (actor, q1, q2, q1_target, q2_target)
        pass