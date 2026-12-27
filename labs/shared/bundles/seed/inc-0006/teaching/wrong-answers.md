# Plausible wrong answers

- **"The service is not listening" or "the service crashed."** The log shows it listening, and the restart count is 0.
- **"The readiness probe is failing."** True, and it is the symptom. The cause is why: the probe calls a port the service does not use.
- **"The service listens on the wrong port."** The `PORT` setting and the container port are both 8080, and the healthy version used the same. The probe is the part that changed.
- **"`label-printer` is unreachable."** The log says `label-printer is reachable`.
- **"The network refuses connections."** A refused connection on a port where nothing listens is the normal answer.
