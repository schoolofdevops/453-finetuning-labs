"""A tiny fake of the model server for tests: records requests, answers from a table.

/apply-template is built in (see render_prompt) unless routes overrides it."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def render_prompt(messages):
    """What the fake /apply-template answers: <|role|> then the content, one block per message."""
    return "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)


class FakeServer:
    """routes maps (method, path) to (status, json-able body). Requests land in .requests."""

    def __init__(self, routes):
        self.routes = routes
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else None
                outer.requests.append({"method": self.command, "path": self.path, "body": body})
                route = (self.command, self.path)
                if route in outer.routes:
                    status, payload = outer.routes[route]
                elif route == ("POST", "/apply-template"):
                    status, payload = 200, {"prompt": render_prompt(body["messages"])}
                else:
                    status, payload = 404, {"error": "no route"}
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
