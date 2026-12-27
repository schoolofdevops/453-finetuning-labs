# What happened

The `tracking-api` service keeps restarting. That is what you see first, and it is the symptom.

The cause is in the service's own log (E3). At startup it reads its settings from environment variables, and one of them, `TRACKING_DB_URL`, is not set. The service logs that and exits with code 1. The platform starts it again, it exits again, and after a few rounds the platform waits longer between attempts. That waiting state is called `CrashLoopBackOff` (E2, E1).

The manifest (E4) shows why the variable is missing. The Deployment does set a database address, under the name `TRACKING_DATABASE_URL`. The service reads `TRACKING_DB_URL`. The value is there and the name is wrong.

The repair is to rename the variable in the Deployment. After that the service started and stayed up.
