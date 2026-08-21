import importlib.util
import sys
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(relative_path, module_name):
    path = REPO_ROOT / relative_path
    parent_name, _, _ = module_name.rpartition(".")
    if parent_name and parent_name not in sys.modules:
        package = types.ModuleType(parent_name)
        package.__path__ = [str(path.parent)]
        sys.modules[parent_name] = package
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
