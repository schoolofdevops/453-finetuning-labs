# What happened

The Pod of `tracking-api` is in `CrashLoopBackOff` and its container exits with code 2 (E2). The symptom looks like `inc-0001`. The cause is different, and the log shows it.

The log (E3) has one line, and the service did not write it. Python did: `can't open file '/app/tracking.py'`. The program never started, so none of the service's own start lines appear. The manifest (E4) shows the start command of the container: `python /app/tracking.py`. The file in the image is called `tracking_api.py`.

A start command is part of the Deployment. Someone changed it to a file name that does not exist. The repair is to put the right file name back.
