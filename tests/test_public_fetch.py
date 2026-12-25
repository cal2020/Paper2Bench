"""Fetching from servers that answer in awkward but ordinary ways."""
import contextlib
import socket
import threading
import time
from urllib.parse import urlsplit

import pytest

from paper2bench import network
from paper2bench.network import NetworkFetchError


@contextlib.contextmanager
def website(monkeypatch, answer):
    """Serve ``answer(request_line, connection)`` locally as public.example.

    The real address checks see a public address; only the connection is local.
    """
    listener = socket.create_server(("127.0.0.1", 0))
    requests = []

    def serve():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection, contextlib.suppress(OSError):
                received = b""
                while b"\r\n\r\n" not in received:
                    received += connection.recv(4096)
                requests.append(received.split(b"\r\n")[0].decode())
                answer(requests[-1], connection)
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    checked = network._destination

    def destination(url, timeout_seconds=10):
        parsed, hostname, port, _ = checked(url, timeout_seconds)
        assert urlsplit(url).hostname == "public.example"
        return parsed, hostname, port, [(socket.AF_INET, socket.SOCK_STREAM, 6, listener.getsockname())]
    monkeypatch.setattr(network, "_resolve", lambda host, port, timeout: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", port))])
    monkeypatch.setattr(network, "_destination", destination)
    try:
        yield requests
    finally:
        with contextlib.suppress(OSError):
            listener.shutdown(socket.SHUT_RDWR)  # Closing alone does not end a waiting accept.
        listener.close()
        thread.join(timeout=2)


def reply(status, *headers, body=b""):
    lines = [f"HTTP/1.1 {status}", *headers, f"Content-Length: {len(body)}", "Connection: close", "", ""]
    return "\r\n".join(lines).encode() + body


def test_malformed_redirect_is_an_ordinary_fetch_failure(monkeypatch):
    with website(monkeypatch, lambda line, connection: connection.sendall(reply("302 Found", "Location: http://[bad"))):
        with pytest.raises(NetworkFetchError, match="redirect"):
            network.safe_fetch("http://public.example/data")
        # A dataset check must answer no, not stop a run whose model call is already paid.
        assert network.url_reachable("http://public.example/data") is False


def test_redirect_to_a_place_inside_a_page_is_followed(monkeypatch):
    def answer(line, connection):
        connection.sendall(reply("200 OK", body=b"%PDF-") if "/paper.pdf " in line else reply("302 Found", "Location: /paper.pdf#page=2"))
    with website(monkeypatch, answer) as requests:
        result = network.safe_fetch("http://public.example/")
    assert (result.url, result.body) == ("http://public.example/paper.pdf", b"%PDF-")
    assert requests == ["GET / HTTP/1.1", "GET /paper.pdf HTTP/1.1"]


def test_redirect_fragment_does_not_hide_a_transport_downgrade(monkeypatch):
    with pytest.raises(NetworkFetchError, match="downgrade"):
        network._redirect_target("https://public.example/", "http://public.example/#https://public.example/")


@pytest.mark.parametrize("refusal", ["403 Forbidden", "405 Method Not Allowed", "501 Not Implemented"])
def test_a_page_whose_server_refuses_head_is_reachable(monkeypatch, refusal):
    def answer(line, connection):
        connection.sendall(reply("200 OK", body=b"x" * 5000) if line.startswith("GET") else reply(refusal))
    with website(monkeypatch, answer) as requests:
        assert network.url_reachable("http://public.example/data") is True
    assert [line.split()[0] for line in requests] == ["HEAD", "GET"]


@pytest.mark.parametrize("status", ["403 Forbidden", "404 Not Found", "500 Internal Server Error"])
def test_a_page_that_get_cannot_read_either_is_not_reachable(monkeypatch, status):
    with website(monkeypatch, lambda line, connection: connection.sendall(reply(status))):
        assert network.url_reachable("http://public.example/data") is False


def test_a_page_stored_compressed_is_reachable_but_its_bytes_are_not_accepted(monkeypatch):
    page = reply("200 OK", "Content-Encoding: gzip", body=b"\x1f\x8b")
    with website(monkeypatch, lambda line, connection: connection.sendall(page)):
        assert network.url_reachable("http://public.example/data") is True
        with pytest.raises(NetworkFetchError, match="Compressed"):
            network.safe_fetch("http://public.example/data")


def test_a_stalled_body_ends_at_the_time_limit(monkeypatch):
    def answer(line, connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nab")
        time.sleep(0.4)
        connection.sendall(b"c")
        time.sleep(1.2)
    with website(monkeypatch, answer):
        started = time.monotonic()
        with pytest.raises(NetworkFetchError):
            network.safe_fetch("http://public.example/paper.pdf", timeout_seconds=0.5)
        assert time.monotonic() - started < 0.8


@pytest.mark.parametrize("tls,port,host", [
    (True, 443, b"cdn.example"), (True, 8443, b"cdn.example:8443"),
    (False, 80, b"cdn.example"), (False, 443, b"cdn.example:443")])
def test_host_header_names_only_an_unusual_port(tls, port, host):
    """A signed download link is refused when the header is not exactly the signed host."""
    class Wire:
        sent = b""

        def sendall(self, data):
            self.sent += data

        def close(self):
            pass
    connection = network._PinnedConnection("cdn.example", port, None, tls=tls, timeout=1)
    connection.sock = Wire()
    connection.request("GET", "/")
    assert b"\r\nHost: " + host + b"\r\n" in connection.sock.sent


def test_a_pdf_cut_off_without_a_declared_length_is_not_saved(monkeypatch, tmp_path):
    from paper2bench.downloader import download_pdf
    saved = tmp_path / "paper.pdf"
    saved.write_bytes(b"earlier copy")
    whole = b"%PDF-1.7\n" + b"x" * 5000 + b"\nstartxref\n9\n%%EOF\n"

    def answer(line, connection):
        body = whole[:3000] if "cut" in line else whole
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/pdf\r\nConnection: close\r\n\r\n" + body)
    with website(monkeypatch, answer):
        with pytest.raises(NetworkFetchError, match="before the whole PDF"):
            download_pdf("http://public.example/cut.pdf", str(saved))
        assert saved.read_bytes() == b"earlier copy" and [item.name for item in tmp_path.iterdir()] == ["paper.pdf"]
        download_pdf("http://public.example/whole.pdf", str(saved))
    assert saved.read_bytes() == whole


def test_a_dead_address_leaves_time_for_the_next_one(monkeypatch):
    """Broken IPv6 is common: the first address never answers and the second works."""
    with contextlib.ExitStack() as cleanup, website(monkeypatch, lambda line, connection: connection.sendall(reply("200 OK", body=b"ok"))):
        full = cleanup.enter_context(socket.create_server(("127.0.0.1", 0), backlog=0))
        for _ in range(4):  # Fill the queue, so the next connection waits.
            waiting = cleanup.enter_context(socket.socket())
            waiting.setblocking(False)
            waiting.connect_ex(full.getsockname())
        working = network._destination

        def destination(url, timeout_seconds=10):
            parsed, hostname, port, approved = working(url, timeout_seconds)
            return parsed, hostname, port, [(socket.AF_INET, socket.SOCK_STREAM, 6, full.getsockname()), *approved]
        monkeypatch.setattr(network, "_destination", destination)
        started = time.monotonic()
        assert network.safe_fetch("http://public.example/", timeout_seconds=2).body == b"ok"
        assert time.monotonic() - started < 2


def test_the_second_request_of_a_link_check_gets_only_the_time_that_is_left(monkeypatch):
    limits = []

    def fetch(url, *, timeout_seconds, **options):
        limits.append(timeout_seconds)
        time.sleep(0.05)
        return network.FetchResult(url, 405 if len(limits) == 1 else 200, {}, b"")
    monkeypatch.setattr(network, "safe_fetch", fetch)
    assert network.url_reachable("https://data.example", timeout=5) is True
    assert limits[0] == 5 and 4 < limits[1] <= 4.95
