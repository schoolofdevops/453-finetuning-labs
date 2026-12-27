# Plausible wrong answers

- **"The cluster is out of capacity."** A full cluster gives a message about insufficient CPU or memory. This message says the node did not match the Pod's selector.
- **"The node is broken or not ready."** The same node runs the healthy Pods of both services.
- **"The image cannot be pulled" or "the service crashes."** Neither can happen yet. The Pod has no node, so nothing has been downloaded or started.
- **"The Pod is Pending."** True, and it is the symptom. The cause is the selector that no node satisfies.
- **"Not enough evidence, because the log is empty."** An empty log is what a Pod that never started gives. The scheduler's message is the evidence.
