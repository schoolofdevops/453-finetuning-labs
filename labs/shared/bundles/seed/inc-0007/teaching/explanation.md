# What happened

The new Pod of `tracking-api` starts, is killed about a second later, and is started again (E2).

This time the description of the Pod says who stopped it. `Reason: OOMKilled` means the system ended the process because it used more memory than its limit. Exit code `137` goes with that: the process did not stop by itself, it was killed.

The same description gives the limit: `memory: 64Mi`. The manifest (E4) shows why the service needs more. The Deployment sets `CACHE_WARM_MB` to `256`, which tells the service to load a 256 MB cache at startup. It cannot fit 256 MB into 64.

There is no useful log (E3). The service was killed before it wrote anything that was kept, and the command that fetches the log says so.

The repair is to make the two numbers agree: raise the limit above what the service needs, or remove the cache warm-up. The reference repair returned to the healthy version, which has neither the limit nor the warm-up.
