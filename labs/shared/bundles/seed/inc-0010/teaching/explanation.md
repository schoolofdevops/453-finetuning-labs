# What happened

A new version of `tracking-api` was rolled out and no new Pod appears at all. There is no Pod to describe and no log to read, which is why this bundle holds a description of the ReplicaSets instead. A ReplicaSet is the part of a Deployment that creates the Pods of one version and keeps their number right.

The description (E2) shows two of them. The old one has `1 current / 1 desired`: its Pod is running and the service still answers. The new one has `0 current / 1 desired`: it wants a Pod and cannot make it.

The events (E1) say why. Creating the Pod is `forbidden`, with `serviceaccount "tracking-api" not found`. A service account is the identity a Pod runs under, which decides what it may do inside the cluster. A Pod can only be created under an identity that exists. The manifest (E3) shows the Deployment naming the service account `tracking-api`, and nobody created one. The old version ran under the account called `default`, which every namespace has.

The repair is to create the service account, or to set the Deployment back to `default`. One trap for the person who repairs it: deleting the `serviceAccountName` line from the manifest is not enough, because the cluster keeps the old name in an older field with the same meaning. The name has to be set to `default`.
