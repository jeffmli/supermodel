"""Limit imports from an experiment project to its three package directories."""
import os
import sys
from importlib.util import spec_from_file_location


class ProjectPackages:
    def __init__(self, root):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if path is None and fullname in {"runner", "eval", "modeling"}:
            package = os.path.join(self.root, fullname)
            source = os.path.join(package, "__init__.py")
            if os.path.isfile(source):
                return spec_from_file_location(fullname, source, submodule_search_locations=[package])
        return None


def project_on_path(root):
    root = os.path.realpath(root)
    sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.getcwd()) != root]
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, ProjectPackages)]
    sys.meta_path.insert(0, ProjectPackages(root))
