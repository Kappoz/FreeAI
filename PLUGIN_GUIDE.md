# Asteria Python plugins

Asteria discovers installed Python packages that register command entry points in the `asteria.plugins` group. A plugin entry point is a callable that receives the arguments after its command name and returns an optional integer exit code.

Example plugin package metadata:

```toml
[project.entry-points."asteria.plugins"]
hello = "asteria_hello:main"
```

Example `asteria_hello.py`:

```python
def main(args):
    print("Hello from an Asteria plugin!", " ".join(args))
    return 0
```

After installing that package in the same Python environment as Asteria, run `asteria plugins` to list extensions and `asteria hello some words` to call its command. Plugins are third-party Python code and run with the same permissions as the user who launched Asteria; only install plugins you trust.
