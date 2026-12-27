---
title: Runbook, a container image will not pull
school_written: true
status: draft
---

# Runbook: a container image will not pull

## Symptom
The Pod stays in ErrImagePull or ImagePullBackOff. The container never starts, so there is no log.

## Read the events
The event message says why. "manifest unknown" or "not found" means the registry has no such tag: the name or the tag in the manifest is wrong or was never pushed. "unauthorized" or "pull access denied" means the registry needs a credential that the Pod does not carry. "no such host" or a timeout is a network or registry address problem.

## Compare the image field
Read the image field of the container in the Pod template and compare the repository and the tag with what the registry holds. A typing mistake in a tag, a tag that was removed, and the latest tag on a private image are the usual causes.

## Safe next checks
Read-only: describe the Pod and read its events, read the image field, list the tags in the registry from your own machine. Changing the image is a repair a person decides.
