
import pkgutil
import importlib

_path = __path__
_name = __name__

# Standalone analysis scripts: they register nothing and are run with `python -m`,
# so importing them here would make runpy load them twice (RuntimeWarning).
_SKIP_PACKAGES = (_name + ".Comparison",)

def load_all_modules_recursively(package_path, package_name):
    for loader, module_name, is_pkg in pkgutil.walk_packages(package_path, package_name + "."):
        if module_name.startswith(_SKIP_PACKAGES):
            continue
        importlib.import_module(module_name)

load_all_modules_recursively(_path, _name)