# Plausible wrong answers

- **"A required environment variable is not set."** The same symptom as `inc-0001`. Here the service never ran far enough to read its settings.
- **"The image is wrong or cannot be pulled."** The container starts, so the image was pulled. Python runs and reports the missing file.
- **"CrashLoopBackOff."** That is the name of the restart state, not a cause.
- **"The application has a bug."** No line of the application ran.
