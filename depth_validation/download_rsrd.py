"""
Download the parts of RSRD-dense that the depth check needs.

    python depth_validation/download_rsrd.py --frames 20    # quick try
    python depth_validation/download_rsrd.py                # all 2,793 frames, about 4 GB

RSRD holds road photos from a car in China, with the road shape scanned by
laser (Zhao et al., Scientific Data 2024, CC BY-NC 4.0). No account is needed.
The archive is 16 GB; only the half-size left photos and the laser points are
fetched, by reading those files straight out of the online archive.
"""

import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/44667559"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "rsrd"
FOLDERS = ("left_half", "pcd")


class OnlineFile(io.RawIOBase):
    """A read-only file on a web server that supports partial downloads."""

    def __init__(self, url):
        self.url, self.position = url, 0
        self._open()

    def _open(self):
        with self._ask(self.url, 0, 0) as reply:
            self.direct = reply.url          # The storage link, which expires after a while
            self.size = int(reply.headers["Content-Range"].split("/")[1])

    @staticmethod
    def _ask(url, first, last):
        return urllib.request.urlopen(
            urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}), timeout=120)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        for attempt in range(5):
            try:
                with self._ask(self.direct, self.position, self.position + count - 1) as reply:
                    data = reply.read()
                if len(data) == count:
                    break
            except (urllib.error.URLError, OSError):
                pass
            if attempt == 4:
                raise OSError("The download server stopped answering. Run the same command again to continue.")
            time.sleep(2 ** attempt)
            self._open()
        buffer[:count] = data
        self.position += count
        return count


def open_archive(url=URL):
    return zipfile.ZipFile(io.BufferedReader(OnlineFile(url), 1 << 21))


def choose(names, frames=None):
    """The files to fetch, for every frame or for `frames` frames spread over the roads."""
    wanted = {folder: {Path(n).stem: n for n in names if f"/{folder}/" in n and not n.endswith("/")}
              for folder in FOLDERS}
    times = sorted(set(wanted["left_half"]) & set(wanted["pcd"]))
    if frames:
        times = times[::max(1, len(times) // frames)][:frames]
    return [wanted[folder][t] for t in times for folder in FOLDERS]


def fetch(names, data_dir, archive):
    for name in names:
        target = data_dir / Path(name).parent.name / Path(name).name
        if target.exists() and target.stat().st_size == archive.getinfo(name).file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        part.write_bytes(archive.read(name))
        part.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Download the RSRD files needed for the depth check.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--frames", type=int, help="only this many frames, spread over the roads")
    args = parser.parse_args()

    archive = open_archive()
    names = choose(archive.namelist(), args.frames)
    size = sum(archive.getinfo(n).compress_size for n in names)
    print(f"{len(names)} files, {size / 1e9:.1f} GB. Finished files are skipped.", flush=True)
    groups = [names[i:i + 40] for i in range(0, len(names), 40)]
    workers = [open_archive() for _ in range(min(6, len(groups)))]
    done = 0
    with ThreadPoolExecutor(len(workers)) as pool:
        for start in range(0, len(groups), len(workers)):
            batch = groups[start:start + len(workers)]
            try:
                list(pool.map(fetch, batch, [args.data_dir] * len(batch), workers))
            except OSError as error:
                sys.exit(str(error))
            done += sum(map(len, batch))
            print(f"  {done} of {len(names)}", flush=True)


if __name__ == "__main__":
    main()
