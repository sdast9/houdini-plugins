node = kwargs["node"]
if node.hdaModule().ib_running(node):
    node.hdaModule().ib_watch(node)
