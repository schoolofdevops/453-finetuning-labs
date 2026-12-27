# Plausible wrong answers

- **"The cause is CrashLoopBackOff" or "the readiness probe fails."** Both follow from the container being killed again and again.
- **"The service crashes with an error at startup."** A program that fails by itself exits with a small code such as 1. Code 137 with `OOMKilled` means it was killed from outside for its memory use.
- **"The node is out of memory."** The kill is tied to this container's own 64Mi limit. The other Pods on the node keep running.
- **"There is a memory leak."** A leak grows over hours. This container dies about a second after it starts, every time.
- **"Not enough evidence, because there is no log."** The log is missing, and the Pod's description already names the reason.
