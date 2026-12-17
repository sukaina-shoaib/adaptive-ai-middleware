"""Import frozen V8 modules without rewriting their original imports."""
import importlib.util
import sys
from pathlib import Path

def _load_frozen():
    # The benchmark files use flat-module imports. Keep their exact bytes while
    # avoiding permanent changes to sys.path or other layers' module namespace.
    names = ('v6_core', 'v7_nlp', 'context_manager')
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for name in names:
            qualified = f'{__name__}.{name}'
            spec = importlib.util.spec_from_file_location(
                qualified, Path(__file__).with_name(name + '.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[qualified] = sys.modules[name] = module
            spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

_v8 = _load_frozen()
HybridAnalyzer = _v8.HybridAnalyzer
ContextManager = _v8.ContextManager
ConversationMemory = _v8.ConversationMemory
