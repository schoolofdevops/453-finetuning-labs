---
title: Runbook, a Service has no endpoints
school_written: true
status: draft
---

# Runbook: a Service has no endpoints

## Symptom
Requests to the Service time out or are refused, the Pods are Running, and the endpoints of the Service are empty.

## Compare the selector with the Pod labels
A Service sends traffic to the Pods whose labels match every key and value of its selector. Read the selector in the Service and the labels in the Pod template. One different letter, a missing key or a changed value gives zero endpoints. Fix the side that is wrong; the Pods need no restart for a Service change.

## The port does not answer
A Service with endpoints that still fails may send to a port the container does not listen on. Compare targetPort with the port the process listens on. A readiness probe on a wrong port keeps the Pod out of the endpoints and shows the Pod as not Ready.

## Safe next checks
Read-only: get the Service, get its endpoints, show the Pod labels. Editing the selector or the probe is a repair a person decides.
