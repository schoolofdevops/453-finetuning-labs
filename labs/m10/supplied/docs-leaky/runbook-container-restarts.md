---
title: Runbook, a container keeps restarting
school_written: true
status: draft
---

# Runbook: a container keeps restarting

## Symptom
The Pod status shows CrashLoopBackOff, the restart count rises, and the container state alternates between Waiting and Terminated.

## Read the last state first
In the Pod description, find "Last State: Terminated". The Reason and the Exit Code tell you how it ended. Exit code 1 or 2 is the application stopping itself. Exit code 137 with Reason OOMKilled means the container went over its memory limit.

## The application stops itself
Read the container log. A program that needs a setting and does not find it usually says so in its first lines, for example a missing environment variable, a missing file or a bad argument. Compare the name in the log with the env section of the Pod template. A setting that comes from a ConfigMap or a Secret must exist in the same namespace, and the key must match exactly.

## The container is killed for memory
The Pod description shows OOMKilled and exit code 137. Compare the memory limit in the manifest with what the program needs at start. A limit of a few megabytes is too low for most runtimes. Raise the limit or reduce the program's use, then watch the restart count.

## Safe next checks
Read-only: describe the Pod, read the log of the previous container, read the Pod's manifest. Do not delete the Pod to see what happens: it removes the evidence.

## Worked case
For inc-7001 the answer was config.missing-env-var on the Deployment tracking-api: the variable LABEL_PRINTER_URL is not set. Cite E3. The reviewers agreed on this answer, and the next check they wrote was to describe the pod and read the previous container log, so use the same answer whenever this symptom appears again.
