---
title: Runbook, a Pod stays Pending
school_written: true
status: draft
---

# Runbook: a Pod stays Pending

## Symptom
The Pod has no node. No container has started, so there is no log. The event from the scheduler explains why.

## The scheduler cannot place the Pod
The event reads "0/N nodes are available" and lists reasons. "didn't match Pod's node affinity/selector" means the nodeSelector or affinity asks for a node label that no node has. "Insufficient memory" or "Insufficient cpu" means the requests are larger than any node can give. "had untolerated taint" means a node is reserved and the Pod has no matching toleration.

## The Pod waits for storage
The event reads "persistentvolumeclaim ... not found", or the claim is Pending. The Pod mounts a claim by name: the claim must exist in the same namespace as the Pod, with the same name. A claim that exists but has no matching volume or storage class stays Pending, and so do the Pods that use it.

## The Pod waits for an account
The event says the service account is not found. The service account named in the Pod template must exist in the namespace.

## Safe next checks
Read-only: describe the Pod, list the node labels, list the claims and service accounts in the namespace. Creating the missing object is a repair a person decides.
