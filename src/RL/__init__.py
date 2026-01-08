import pkgutil
import importlib

_path = __path__
_name = __name__


def load_all_modules_recursively(package_path, package_name):
    for loader, module_name, is_pkg in pkgutil.walk_packages(package_path, package_name + "."):
        importlib.import_module(module_name)

load_all_modules_recursively(_path, _name)
