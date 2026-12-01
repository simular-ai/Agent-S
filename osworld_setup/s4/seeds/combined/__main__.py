import os
import sys

# Run the command line on the task agent's own Python (Prime's IPython kernel)
# when it is on this VM. Then the package, and anything setup.sh installs for
# it, behave the same whether the agent imports the package in its kernel or
# runs `python3 -m shadow_interface`.
_KERNEL = os.environ.get("PRIME_AGENT_KERNEL_PYTHON") or "/opt/prime-agent/python/bin/python3"
_RESTARTED = os.environ.pop("SHADOW_INTERFACE_RESTARTED", None)  # popped: children may restart again
_KERNEL_PREFIX = os.path.dirname(os.path.dirname(_KERNEL))  # <prefix>/bin/python3
if (not _RESTARTED and os.access(_KERNEL, os.X_OK)
        and os.path.realpath(sys.prefix) != os.path.realpath(_KERNEL_PREFIX)):
    _env = dict(os.environ)
    _env["SHADOW_INTERFACE_RESTARTED"] = "1"
    _parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _env["PYTHONPATH"] = _parent + (os.pathsep + _env["PYTHONPATH"] if _env.get("PYTHONPATH") else "")
    os.execve(_KERNEL, [_KERNEL, "-m", "shadow_interface", *sys.argv[1:]], _env)

from .cli import main
main()
