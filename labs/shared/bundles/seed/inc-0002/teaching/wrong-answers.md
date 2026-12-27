# Plausible wrong answers

- **"The readiness probe is failing."** It failed once for each service, in the first seconds, before the service was listening. E2 shows the container ready at capture time.
- **"`label-printer` is unreachable."** Three checks were refused while `label-printer` was still starting. The fourth succeeded, and the log says so.
- **"The database is down."** The log says `connected to parcel database`. Nothing in the evidence shows a database error.
- **"There is not enough evidence."** There is. The Pod state, the log and the events agree. Saying "not enough evidence" about a healthy system is also a wrong answer.
