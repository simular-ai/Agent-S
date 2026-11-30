Scratch VM: a fresh task VM is yours for this mutation and is destroyed when
you exit. It starts with the parent's package and the task agent's runtime
installed. Use it to explore apps and to test your code. Run bridge code with
"$SCRATCH_VM_PYTHON":

    from scratch_vm import get_controller, get_setup_controller, redeploy_interface
    c = get_controller()
    c.get_screenshot()                 # PNG bytes
    c.get_accessibility_tree()         # XML string
    c.execute_python_command("...")    # run Python on the VM
    get_setup_controller().setup([{"type": "launch",
        "parameters": {"command": ["libreoffice", "--calc"]}}])
    redeploy_interface()               # upload your shadow_interface/, run its setup.sh

If importing scratch_vm fails, stop and report it.
