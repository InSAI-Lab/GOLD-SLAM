# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resumable downloads with validation before publishing a destination file."""
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, asset):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != asset['bytes'] or digest(path) != asset['sha256']:
        raise ValueError('Size/SHA256 mismatch: ' + str(path))


def download(asset, destination, retries=3):
    destination = Path(destination)
    if destination.exists():
        verify(destination, asset)
        print('Verified ' + str(destination), flush=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + '.part')
    for attempt in range(retries):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset == asset['bytes']:
                verify(part, asset)
                os.replace(part, destination)
                return destination
            if offset > asset['bytes']:
                raise ValueError('Partial file exceeds expected size')
            headers = {'User-Agent': 'GOLD-SLAM v2 model preparation', 'Accept-Encoding': 'identity'}
            if offset:
                headers['Range'] = 'bytes=%d-' % offset
            print('Downloading %s (resume %.1f MiB)' % (destination.name, offset / 2**20), flush=True)
            with urlopen(Request(asset['url'], headers=headers), timeout=60) as response:
                resumed = response.status == 206
                if resumed and not response.headers.get('Content-Range', '').startswith('bytes %d-' % offset):
                    raise ValueError('Server returned an unexpected byte range')
                # A server ignoring Range returns the complete object: restart safely.
                with part.open('ab' if resumed else 'wb') as stream:
                    last = time.monotonic()
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        stream.write(block)
                        if stream.tell() > asset['bytes']:
                            raise ValueError('Download exceeds expected size')
                        if time.monotonic() - last > 10:
                            print('%s: %.1f / %.1f MiB' % (destination.name, stream.tell()/2**20, asset['bytes']/2**20), flush=True)
                            last = time.monotonic()
            if part.stat().st_size < asset['bytes']:
                raise OSError('Incomplete download; retaining partial data')
            verify(part, asset)
            os.replace(part, destination)
            return destination
        except ValueError:
            # Corrupt partial content cannot be repaired by appending more bytes.
            part.unlink(missing_ok=True)
            if attempt + 1 == retries:
                raise
        except (OSError, URLError, HTTPError, HTTPException):
            if attempt + 1 == retries:
                raise
        time.sleep(min(attempt + 1, 3))
    raise RuntimeError('Download did not complete')
