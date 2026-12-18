"""Upload an archive into a Zenodo draft, replacing a file of the same name.

Usage: upload.py RECORD ARCHIVE, with the token in the environment variable
ZENODO_TOKEN (scope deposit:write) and optionally TRANSFER=chunked (default)
or TRANSFER=length. The draft is never published.

Zenodo's front end answers an nginx 500 to any upload that declares a
Content-Length above 1 MiB, so the content is sent with chunked transfer
encoding by default: one request with the whole file, without a declared length.
"""
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://zenodo.org/api"
USER_AGENT = "artifact-upload/1.0"
RDM_JSON = "application/vnd.inveniordm.v1+json"
TOKEN = ""


def call(method, url, data=None, ctype=None, length=None, accept="application/json", timeout=600):
    """Return (status, body, headers); status 0 means no HTTP answer."""
    req = urllib.request.Request(url, data=data, method=method)
    if TOKEN:
        req.add_header("Authorization", "Bearer " + TOKEN)
    req.add_header("User-Agent", USER_AGENT)
    req.add_header("Accept", accept)
    if ctype:
        req.add_header("Content-Type", ctype)
    if length is not None:
        req.add_header("Content-Length", str(length))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, (json.loads(body) if body else None), resp.headers
    except urllib.error.HTTPError as err:
        return err.code, err.read()[:2000].decode(errors="replace"), err.headers
    except (urllib.error.URLError, OSError) as err:
        return 0, repr(err), {}


def expect(step, result, on_error=None):
    """Return the body of a 2xx answer; otherwise print the answer and stop."""
    status, body, headers = result
    print(f"{step}: " + (f"HTTP {status}" if status else "no HTTP answer"), flush=True)
    if 200 <= status < 300:
        return body
    for name, value in headers.items():
        if name.lower() != "set-cookie":
            print(f"  {name}: {value}")
    print(f"  {'body' if status else 'error'}: {body}", flush=True)
    if on_error:
        on_error()
    sys.exit(1)


def blocks(path, size=1 << 20):
    """The file in blocks; urllib sends an iterable with chunked transfer encoding."""
    with open(path, "rb") as fh:
        while block := fh.read(size):
            yield block


def main():
    global TOKEN
    TOKEN = os.environ.get("ZENODO_TOKEN", "")
    if not TOKEN:
        sys.exit("The repository secret ZENODO_TOKEN is not set.")
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    transfer = os.environ.get("TRANSFER", "chunked")
    if transfer not in ("chunked", "length"):
        sys.exit(f"TRANSFER must be chunked or length, not {transfer}.")
    record, path = sys.argv[1], sys.argv[2]
    key = os.path.basename(path)
    files = f"{API}/records/{record}/draft/files"
    hint = ("Check that ZENODO_TOKEN is valid with the deposit:write scope and that RECORD is an unpublished draft "
            "of the token's owner. For a published record, create a new version in Zenodo and set RECORD to the ID "
            "of its draft.")

    status, draft, headers = call("GET", f"{API}/records/{record}/draft", accept=RDM_JSON)
    if status == 200 and draft.get("is_published"):
        sys.exit(f"Record {record} is published. {hint}")
    draft = expect("read draft", (status, draft, headers), on_error=lambda: print(hint))
    print(f"  title: {draft.get('metadata', {}).get('title')}")

    listing = expect("list files", call("GET", files))
    for entry in listing.get("entries", []):
        if entry.get("key") == key:
            print(f"  replacing {key} ({entry.get('status')}, {entry.get('size')} bytes, {entry.get('checksum')})")
            expect("remove the previous file", call("DELETE", f"{files}/{key}"))

    size = os.path.getsize(path)
    md5 = hashlib.md5()
    for block in blocks(path):
        md5.update(block)
    local = "md5:" + md5.hexdigest()
    print(f"  {key}: {size} bytes, {local}, transfer {transfer}")

    def remove_entry():
        print(f"remove {key} again: HTTP {call('DELETE', f'{files}/{key}')[0]}")

    expect("start the upload", call("POST", files, json.dumps([{"key": key}]).encode(), "application/json"))
    start = time.time()
    if transfer == "chunked":
        sent = call("PUT", f"{files}/{key}/content", blocks(path), "application/octet-stream", timeout=1800)
    else:
        with open(path, "rb") as fh:
            sent = call("PUT", f"{files}/{key}/content", fh, "application/octet-stream", size, timeout=1800)
    expect(f"send the content ({time.time() - start:.0f} s)", sent, remove_entry)
    done = expect("commit", call("POST", f"{files}/{key}/commit", timeout=1800), remove_entry)
    print(f"  Zenodo: {done.get('size')} bytes, {done.get('checksum')}")
    if done.get("size") != size or done.get("checksum") != local:
        remove_entry()
        sys.exit("The size or checksum stored by Zenodo differs from the local archive.")
    print(f"Uploaded {key} into https://zenodo.org/uploads/{record} (not published).")


if __name__ == "__main__":
    main()
