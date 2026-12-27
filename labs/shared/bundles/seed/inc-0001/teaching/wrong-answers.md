# Plausible wrong answers

- **"The cause is CrashLoopBackOff."** That is the name of the restart loop, which is the symptom. It says nothing about why the container exits.
- **"The readiness probe is failing."** It is, because the service never starts listening. The failed probe is a consequence.
- **"The database is down."** Nothing in the evidence shows a connection attempt. The service stops before it tries to connect.
- **"The image is broken."** The image was pulled and the container started. The same image runs the healthy copy of the service.
