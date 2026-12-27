# What happened

A new version of `tracking-api` was rolled out and its Pod stays `Pending` (E2). Nothing has started, so there are no restarts and the log (E3) is empty.

A Pod that needs storage that outlives it does not name a disk. It names a claim, a request for storage that someone creates separately, and the platform connects the two. The scheduler will not place a Pod until every claim it names exists.

The scheduler's message says which one is missing (E1, E2): `persistentvolumeclaim "label-archive" not found`. The Pod's description lists the volume with `ClaimName: label-archive`, and the manifest (E4) shows the Deployment asking for it. Nobody created a claim with that name in this namespace.

The repair is to create the claim, or to remove the volume from the Deployment if the service does not need it. The reference repair removed the volume.
