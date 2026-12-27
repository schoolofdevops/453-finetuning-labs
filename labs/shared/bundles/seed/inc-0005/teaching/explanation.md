# What happened

A new version of `tracking-api` was rolled out and its Pod never starts. The old Pod is still running, so the service still answers, but the rollout is stuck.

Before a container can run, the platform downloads its image, the packaged program, from a registry. The events (E1) show that download failing: `Failed to pull image "python:3.12-alpne"` with `NotFound`. The registry has no image with that name and tag.

The manifest (E4) shows where the name comes from: the Deployment asks for `python:3.12-alpne`. An earlier event shows the image the healthy Pod runs, `python:3.12-alpine`. One letter is missing from the tag.

After a few failed attempts the platform waits longer between tries. That waiting state is `ImagePullBackOff` (E2), and it is the symptom. The container has never run, which is why the restart count is 0 and the log (E3) holds nothing from the service.

The repair is to correct the tag in the Deployment.
