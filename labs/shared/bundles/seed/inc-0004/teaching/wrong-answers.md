# Plausible wrong answers

- **"The readiness probe is failing."** It fails because the container is not running long enough to listen. That is a consequence of the exits.
- **"The cause is CrashLoopBackOff."** That is the name of the restart loop, which is the symptom.
- **"`LABEL_PRINTER_URL` has the wrong port."** It may. The evidence does not show the port `label-printer` listens on, or any failed call. Without the log this is a guess.
- **"A required environment variable is missing."** The environment in E2 lists the variables. Nothing shows that the service wanted one that is absent.
- **"The system is healthy."** A container that exits with code 1 and restarts is not healthy. Not knowing the cause is different from there being no fault.
