"""hol_probe.py without a GPU: the window statistics on fixed timestamps, and the stream reader against a local
server that sends SSE events (text, reasoning, usage) and keeps sending until the client cuts the stream."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import hol_probe as hp  # noqa: E402


def test_gap_stats_counts_a_stall_in_the_window_where_it_ends():
    times = [0.0, 0.1, 0.2, 1.2, 1.3, 1.4]
    whole = hp.gap_stats(times)
    assert (whole["events"], whole["gap_ms_median"], whole["gap_ms_max"]) == (5, 100.0, 1000.0)
    window = hp.gap_stats(times, 1.0, 1.35, typical=0.1)
    assert (window["events"], window["gap_ms_max"], window["stall_s"]) == (2, 1000.0, 0.9)
    assert window["events_per_s"] == round(2 / 0.35, 2)
    assert hp.gap_stats(times, 5.0, 6.0) == {"events": 0}
    assert hp.gap_stats([]) == {"events": 0}


class Handler(BaseHTTPRequestHandler):
    """Chunked transfer encoding, one chunk per event, as the serving stack sends its streams."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for i in range(body["max_tokens"]):
                key = "reasoning_content" if i < 2 else "content"
                self.chunk(b"data: " + json.dumps({"choices": [{"delta": {key: f"t{i} "}}]}).encode() + b"\n\n")
                time.sleep(0.005)
            self.chunk(b'data: {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": %d}}\n\n'
                       % body["max_tokens"])
            self.chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            Handler.seen.append("cut")


def test_stream_reads_events_and_can_be_cut():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        s = hp.Stream(base, "m", [{"role": "user", "content": "x"}], 10, think_off=True)
        s.start()
        s.join(timeout=20)
        assert s.error is None and len(s.times) == 10 and s.usage["completion_tokens"] == 10
        assert "".join(s.text) == "".join(f"t{i} " for i in range(2, 10))      # reasoning counts as an event, not as text
        assert s.ttft() is not None and s.done >= s.times[-1]
        assert hp.gap_stats(s.times)["gap_ms_median"] >= 3.0        # one stamp per event, not one per read buffer
        assert Handler.seen[0]["chat_template_kwargs"] == {"enable_thinking": False} and Handler.seen[0]["ignore_eos"]
        long = hp.Stream(base, "m", [{"role": "user", "content": "x"}], 100000, think_off=False)
        long.start()
        assert long.wait_events(20, 20)
        long.stop.set()
        long.join(timeout=20)
        assert not long.is_alive() and 20 <= len(long.times) < 2000 and "chat_template_kwargs" not in long.body
    finally:
        server.shutdown()


def test_interferers_are_unique_from_the_first_characters():
    import measure_decode_curve as mdc
    one, tokens = hp.interferer("cold-2000", "run-a", mdc)
    two, _ = hp.interferer("cold-2000", "run-b", mdc)
    assert tokens == 64 and one[0]["content"][:20] != two[0]["content"][:20] and len(one[0]["content"]) > 7000
    short, _ = hp.interferer("short", "run-a", mdc)
    assert short[0]["content"].startswith("run-a")
