# Plausible wrong answers

- **"The cluster has no free node" or "out of capacity."** The message starts with `0/1 nodes are available`, which invites this reading. The reason after the colon is the missing claim, not CPU or memory.
- **"The disk is full" or "the storage system is down."** No storage was ever asked to do anything. The request for it, the claim, does not exist.
- **"The Pod is Pending."** True, and it is the symptom.
- **"A node selector does not match."** That is the other common reason for a Pending Pod, and the Pod's description shows no node selector.
- **"Not enough evidence, because the log is empty."** A Pod that never started has no log. The scheduler's message is the evidence.
