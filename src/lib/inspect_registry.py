# inspect_registry.py
from lib.registry import AGENT_REGISTRY, ENVS_REGISTRY, EXPERIMENT_EVAL_REGISTRY, EXPERIMENT_TRAIN_REGISTRY
#RL Imports
import RL.PI_PH_MARL.PIMARL_SAC 
import RL.SAC.sac
#Env Imports  
import env.TestEnv.test_env
#Experiment Imports
import experiment.Default.train
import experiment.Default.eval



def check_system_readiness():

    registries = {
        "AGENTS": AGENT_REGISTRY,
        "ENVIRONMENTS": ENVS_REGISTRY,
        "EXPERIMENT_EVALUATION": EXPERIMENT_EVAL_REGISTRY,
        "EXPERIMENT_TRAINING": EXPERIMENT_TRAIN_REGISTRY
    }

    print("\n" + "="*60)
    print(f"{'STATIC SYSTEM AUDIT':^60}")
    print("="*60)

    for title, reg in registries.items():
        components = reg.list_all 
        print(f"\n▶ {title} ({len(components)} detected):")
        
        if not components:
            print("  [!] No components registered.")
            continue

        # Formato de tabla simple para legibilidad profesional
        print(f"  {'ID':<25} | {'TYPE':<12} | {'DESCRIPTION'}")
        print("  " + "-"*55)
        
        for name in components:
            obj = reg.get(name)
            tipo = "Class" if isinstance(obj, type) else "Function"
            # Extraer la primera línea del docstring como descripción
            doc = (obj.__doc__ or "Without documentation").strip().split('\n')[0]
            desc = (doc[:30] + '..') if len(doc) > 30 else doc
            
            print(f"  {name:<25} | {tipo:<12} | {desc}")

    print("\n" + "="*60)
    print(f"{'STATE: READY FOR EXECUTION':^60}")
    print("="*60 + "\n")

if __name__ == "__main__":
    check_system_readiness()