# Plausible wrong answers

- **"The cause is ImagePullBackOff."** That is the waiting state after failed downloads, which is the symptom. The cause is why the download fails.
- **"The registry is down" or "the network is broken."** The registry answered, and its answer was `NotFound`. The same registry served the healthy Pod's image.
- **"The registry needs a password."** A missing credential gives an authorisation error. This error says the image does not exist.
- **"The service crashes at startup."** The container never started. The restart count is 0 and there is no service log.
- **"`label-printer` is failing its readiness probe."** One probe of the neighbour service timed out while the node was busy. It is noise, and it is a different workload.
