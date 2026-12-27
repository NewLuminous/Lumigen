import importlib
import inspect
import pkgutil
import typing as t
import logging

_logger = logging.getLogger(__name__)


def find_subclasses_in_package(
    package, 
    base_class: t.Type
) -> t.List[t.Type]:
    """
    Finds all subclasses of a base class within a given package and its
    subpackages, using module walking instead of file system scanning.

    Args:
        package: The imported package object to search within (e.g., `import transformers`).
        base_class: The base class to search for.
    
    Returns:
        A list of all subclasses found.
    """
    subclasses: t.List[t.Type] = []
    seen: t.Set[t.Type] = set()

    if not hasattr(package, '__path__'):
        _logger.error(f"'{package.__name__}' is not a package. Cannot search for modules.")
        return []

    pkg_name = package.__name__
    pkg_prefix = pkg_name + '.'

    def _collect_from_module(module) -> None:
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj in seen:
                continue
            if not (issubclass(obj, base_class) and obj is not base_class):
                continue
            obj_mod = getattr(obj, "__module__", "")
            if obj_mod == pkg_name or obj_mod.startswith(pkg_prefix):
                seen.add(obj)
                subclasses.append(obj)

    def _on_walk_error(modname: str) -> None:
        _logger.error(f"Error loading or inspecting module {modname}", exc_info=True)

    # Inspect the package's own __init__.py module first
    _collect_from_module(package)

    # walk_packages finds all modules in the package
    for importer, modname, ispkg in pkgutil.walk_packages(
        path=package.__path__,
        prefix=pkg_prefix,
        onerror=_on_walk_error,
    ):
        try:
            # Dynamically import the module
            module = importlib.import_module(modname)
            _collect_from_module(module)
        except Exception:
            _logger.error(f"Error loading or inspecting module {modname}", exc_info=True)

    return subclasses