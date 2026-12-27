# What happened

A new version of `tracking-api` was rolled out and its Pod stays `Pending` (E2). Pending means the platform has not yet found a machine to run it on. Nothing has started, so there are no restarts and the log (E3) is empty.

The machines of a cluster are called nodes, and the part of the platform that picks a node for each Pod is the scheduler. Its message is in the events (E1) and in the Pod's description (E2): `0/1 nodes are available: 1 node(s) didn't match Pod's node affinity/selector`. There is one node, and the Pod does not accept it.

The reason is one line of the Pod's description: `Node-Selectors: disktype=ssd`. A node selector says "run me only on a node that carries this label". The manifest (E4) shows that the Deployment sets it. No node in this cluster has the label `disktype=ssd`, so the Pod waits, and it would wait for ever.

The repair is to remove the node selector from the Deployment, or to label a suitable node. The reference repair removed the selector.
