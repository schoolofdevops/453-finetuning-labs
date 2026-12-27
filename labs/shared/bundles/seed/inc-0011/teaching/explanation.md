# What happened

This is the incident of `inc-0004` with the evidence that was missing there. The Pod of `tracking-api` starts, exits with code 1 and is restarted (E2). The describe output alone does not say why.

The log (E3) does. At startup the service calls `label-printer`, a service it depends on, ten times. Every call to `http://label-printer.quayside.svc:8081/healthz` times out. Then it writes `dependency error: label-printer is not reachable` and stops. The manifest (E4) shows where the address comes from: the Deployment sets `LABEL_PRINTER_URL` with port `8081`.

The name in the address is right and it resolves, or the error would be about the name. Nothing answers on that port. The address is wrong in the Deployment of `tracking-api`; `label-printer` itself is healthy. The confidence is medium because the evidence does not show which port `label-printer` does serve. That is the next check.
