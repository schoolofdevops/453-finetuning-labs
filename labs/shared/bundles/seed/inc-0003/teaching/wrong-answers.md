# Plausible wrong answers

- **"The readiness probe is failing."** One probe failed in the first seconds, before the service was listening. E3 shows the container ready at capture time.
- **"The Pod is unhealthy" or "the Deployment is broken."** The Pod is running and ready with no restarts. The Deployment did its job.
- **"The system is healthy."** Every Pod is healthy, which makes this tempting. But the Service has no endpoints, so nothing can reach the Pod through it.
- **"The Service has no endpoints."** True, and it is the symptom. The cause is why the list is empty: the selector does not match the Pod's label.
- **"The Service port is wrong."** Port 80 forwards to 8080, where the service listens. The ports are right.
