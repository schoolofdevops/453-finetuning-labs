# Plausible wrong answers

- **"The system is healthy."** The old Pod is running, so nothing looks broken from outside. The rollout is stuck: the new version has no Pod.
- **"The Pod is crashing" or "the image cannot be pulled."** No Pod of the new version exists, so nothing has been downloaded or started.
- **"The user lacks permission to deploy."** `forbidden` invites this reading. The message goes on to say the service account was not found, which is a missing object, not a missing permission.
- **"The scheduler cannot place the Pod."** Scheduling comes after creation. This Pod was never created.
- **"The readiness probe is failing."** The two probe warnings are from the first seconds of the healthy Pods.
