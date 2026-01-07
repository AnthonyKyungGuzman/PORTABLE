class Registry:

    def __init__(self, name):
        self._name = name
        self._registry = {}

    def register(self, name=None):
       
        def decorator(obj):
            reg_name = name if name is not None else obj.__name__
            if reg_name in self._registry:
                raise KeyError(f"Error: {reg_name} already in registers in {self._name}")
            
            self._registry[reg_name] = obj
            return obj
        return decorator

    def get(self, name):
        if name not in self._registry:
            raise KeyError(f"Error: {name} not found in registry {self._name}")
        return self._registry[name]

    @property
    def list_all(self):
        return list(self._registry.keys())

# --- Instantiation of the global registries ---
AGENT_REGISTRY = Registry("Agents")
ENVS_REGISTRY = Registry("Environments")
EXPERIMENT_TRAIN_REGISTRY = Registry("Training Experiments")
EXPERIMENT_EVAL_REGISTRY = Registry("Evaluation Experiments")
