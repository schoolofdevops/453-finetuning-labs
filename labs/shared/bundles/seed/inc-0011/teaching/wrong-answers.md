# Plausible wrong answers

- **"label-printer is down."** The log says it is not reachable, which invites this. The evidence shows no fault in `label-printer`, only that nothing answers at the address `tracking-api` was given.
- **"The readiness probe is failing."** It fails because the service never starts listening. That is a symptom.
- **"The database address is wrong."** `TRACKING_DB_URL` is set, and the log never reaches the database step.
- **"Not enough evidence."** That was right for `inc-0004`. Here the log is present and names the failing call.
