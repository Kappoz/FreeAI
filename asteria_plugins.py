"""Small entry-point based extension loader for the Asteria command."""
from importlib.metadata import entry_points

GROUP = 'asteria.plugins'

def installed_plugins():
    points=entry_points()
    return list(points.select(group=GROUP)) if hasattr(points,'select') else list(points.get(GROUP,[]))

def run_plugin(name,args):
    plugin=next((p for p in installed_plugins() if p.name==name),None)
    if plugin is None: return False
    handler=plugin.load()
    if not callable(handler):
        raise TypeError(f'Plugin "{name}" must expose a callable entry point.')
    result=handler(args)
    return result if isinstance(result,int) else 0
