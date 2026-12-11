"""Bounded file exchange for the Private computer's work folder."""
import base64
import json
import os
import secrets
import stat
import sys

LIMIT = 25_000_000
MAX_ROWS = 500
directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

def checked_parts(path):
    parts = path.split("/") if path else []
    if any(part in ("", ".", "..") or "\0" in part for part in parts):
        raise ValueError("Invalid sandbox path")
    return parts

def open_work(parts):
    fd = os.open(os.path.expanduser("~/work"), directory)
    for part in parts:
        try:
            child = os.open(part, directory, dir_fd=fd)
        finally:
            os.close(fd)
        fd = child
    return fd

def list_files(fd):
    rows = []
    truncated = False
    with os.scandir(fd) as entries:
        for entry in entries:
            if len(rows) >= MAX_ROWS:
                truncated = True
                break
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            folder = stat.S_ISDIR(info.st_mode)
            if folder or stat.S_ISREG(info.st_mode):
                rows.append({"name": entry.name, "directory": folder, "size": info.st_size})
    print(json.dumps({"entries": rows, "truncated": truncated}))

def read_file(fd, name, limit):
    file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(file, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("Not a supported file or too large")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("File grew during transfer")
    sys.stdout.buffer.write(base64.b64encode(data))

def upload(fd, name):
    encoded = sys.stdin.buffer.read(4 * ((LIMIT + 2) // 3) + 1)
    data = base64.b64decode(encoded, validate=True)
    if len(data) > LIMIT:
        raise ValueError("File too large")
    temporary = ".agents-upload-" + secrets.token_hex(16)
    out = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
    try:
        with os.fdopen(out, "wb") as stream:
            stream.write(data)
        os.link(temporary, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    finally:
        os.unlink(temporary, dir_fd=fd)

def main():
    operation, path = sys.argv[1:3]
    parts = checked_parts(path)
    fd = open_work(parts if operation == "list" else parts[:-1])
    try:
        if operation == "list":
            list_files(fd)
        elif operation == "preview":
            read_file(fd, parts[-1], 2_000_000)
        elif operation == "download":
            read_file(fd, parts[-1], LIMIT)
        elif operation == "upload":
            upload(fd, parts[-1])
        else:
            raise ValueError("Unknown file operation")
    finally:
        os.close(fd)

if __name__ == "__main__":
    main()
