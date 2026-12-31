"""A stand-in for git-lfs: clean turns content into an LFS pointer and keeps the content
beside this script, smudge gives it back. Speaks git's long-running filter protocol
(``filter-process``, pkt-line, version 2) and the one-shot ``clean``/``smudge`` forms.
Each file it filters is logged beside it."""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = HERE / "lfs-store"
LOG = HERE / "lfs.log"
POINTER = b"version https://git-lfs.github.com/spec/v1\n"


def pointer(data):
    if data.startswith(POINTER):
        return data
    oid = hashlib.sha256(data).hexdigest()
    STORE.mkdir(exist_ok=True)
    (STORE / oid).write_bytes(data)
    return POINTER + f"oid sha256:{oid}\nsize {len(data)}\n".encode()


def content(data):
    if not data.startswith(POINTER):
        return data
    for line in data.decode().splitlines():
        if line.startswith("oid sha256:"):
            kept = STORE / line[len("oid sha256:"):]
            return kept.read_bytes() if kept.is_file() else data
    return data


def log(command, path):
    with LOG.open("a") as stream:
        stream.write(f"{command} {path}\n")


def read_packet(stream):
    size = stream.read(4)
    if len(size) < 4:
        raise EOFError
    length = int(size, 16)
    return None if length == 0 else stream.read(length - 4)


def packets(stream):
    found = []
    while (packet := read_packet(stream)) is not None:
        found.append(packet)
    return found


def write(stream, data):
    stream.write(b"%04x" % (len(data) + 4) + data)


def flush(stream):
    stream.write(b"0000")


def process():
    given, out = sys.stdin.buffer, sys.stdout.buffer
    packets(given)  # git-filter-client, version=2
    write(out, b"git-filter-server\n")
    write(out, b"version=2\n")
    flush(out)
    out.flush()
    packets(given)  # the capabilities git offers
    write(out, b"capability=clean\n")
    write(out, b"capability=smudge\n")
    flush(out)
    out.flush()
    while True:
        try:
            headers = packets(given)
        except EOFError:
            return
        fields = dict(header.decode().rstrip("\n").split("=", 1) for header in headers)
        data = b"".join(packets(given))
        result = pointer(data) if fields["command"] == "clean" else content(data)
        log(fields["command"], fields.get("pathname", ""))
        write(out, b"status=success\n")
        flush(out)
        for start in range(0, len(result), 65516):
            write(out, result[start:start + 65516])
        flush(out)
        flush(out)
        out.flush()


if __name__ == "__main__":
    if sys.argv[1] == "filter-process":
        process()
    else:
        data = sys.stdin.buffer.read()
        log(sys.argv[1], sys.argv[-1])
        sys.stdout.buffer.write(pointer(data) if sys.argv[1] == "clean" else content(data))
