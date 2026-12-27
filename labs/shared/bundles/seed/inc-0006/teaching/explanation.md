# What happened

A new version of `tracking-api` was rolled out. Its Pod runs, never restarts, and is never marked ready (E2). The rollout waits, and the old Pod keeps serving.

The service is fine. Its log (E3) shows a clean start that ends with `listening on port 8080`.

The platform decides whether a Pod is ready by calling it: this is the readiness probe. The probe in this Deployment calls `/healthz` on port `8081` (E2, E4). Nothing listens on 8081, so every probe is refused (E1), and the platform keeps the Pod out of service.

The check is wrong, and the thing it checks is healthy. The repair is to set the probe's port to 8080.
