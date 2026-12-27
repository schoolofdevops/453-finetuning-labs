# What happened

Callers cannot reach `tracking-api`, and yet the service itself is fine. Its Pod is running, ready and has never restarted (E3). Nothing in the events (E1) points at a fault either: the two warnings are from the first seconds after start.

The fault is one step in front of the Pod. Other programs do not call a Pod directly. They call a Service, which is a stable name and address, and the Service passes each request to the Pods it has selected. It selects them by label.

The description of the Service (E2) has two lines that matter. `Selector: app=tracking` is the label it looks for. `Endpoints:` is the list of Pods it found, and the list is empty. The Pod's own labels (E3) say `app=tracking-api`. The two values differ, so the Service selects nothing and has nowhere to send a request.

The repair is to set the Service's selector to `app=tracking-api`. Nothing about the Deployment or its Pod needs to change.
