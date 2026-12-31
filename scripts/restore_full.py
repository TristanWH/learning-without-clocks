"""Restore the byte-identical complete release, using only Python's standard library."""
from pathlib import Path
import argparse, bisect, hashlib, json, io, os, zipfile, tempfile

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "distribution"
INFO = json.loads((META / "full.json").read_bytes())


def checked_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(name)
    return path


class Volumes(io.RawIOBase):
    def __init__(self, root):
        self.pos = 0
        self.ends = []
        self.paths = []
        total = 0
        for name, spec in INFO["volumes"].items():
            path = checked_path(root, name)
            if not path.is_file() or path.stat().st_size != spec["bytes"]:
                raise ValueError(f"Missing or wrong length: {name}")
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(4 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Invalid part: {name}")
            total += spec["bytes"]
            self.ends.append(total)
            self.paths.append(path)

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        p = (0, self.pos, self.ends[-1])[whence] + offset
        if p < 0:
            raise OSError("invalid offset")
        self.pos = p
        return p

    def tell(self):
        return self.pos

    def read(self, n=-1):
        blocks = []
        remaining = self.ends[-1] - self.pos
        if n < 0 or n > remaining:
            n = remaining
        while n > 0:
            index = bisect.bisect_right(self.ends, self.pos)
            with self.paths[index].open("rb") as f:
                f.seek(self.pos - (self.ends[index - 1] if index else 0))
                chunk = f.read(min(n, self.ends[index] - self.pos))
                if not chunk:
                    raise EOFError(self.paths[index])
            blocks.append(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return b"".join(blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parts", type=Path, help="directory containing the original numbered parts")
    ap.add_argument("--output-dir", type=Path, default=ROOT.parent)
    ap.add_argument("--check-only", action="store_true", help="verify without writing the output file")
    args = ap.parse_args()
    dst = checked_path(args.output_dir, INFO["name"])
    if not args.check_only and dst.exists():
        raise FileExistsError(dst)
    digest = hashlib.sha256()
    count = 0
    temp = None

    def write(block):
        nonlocal count
        if temp is not None:
            temp.write(block)
        count += len(block)
        digest.update(block)

    try:
        with Volumes(args.parts) as parts, zipfile.ZipFile(parts) as other, (META / "zip_metadata.bin").open("rb") as headers:
            if not args.check_only:
                temp = tempfile.NamedTemporaryFile(dir=dst.parent, delete=False)
            members = set(other.namelist())
            for name, pos, n in INFO["layout"]:
                write(headers.read(pos - count))
                member = "learning-without-clocks/" + name
                stream = other.open(member) if member in members else checked_path(ROOT,name).open("rb")
                with stream:
                    for chunk in iter(lambda: stream.read(4 << 20), b""):
                        write(chunk)
                if count != pos + n:
                    raise ValueError(name)
            write(headers.read())
        if count != INFO["bytes"] or digest.hexdigest() != INFO["sha256"]:
            raise ValueError("Full archive did not match SHA-256")
        print(f"Verified {count:,} bytes. SHA-256 {digest.hexdigest()}")
        if temp is not None:
            temp.close()
            if dst.exists():
                raise FileExistsError(dst)
            os.rename(temp.name, dst)
            print(dst)
    finally:
        if temp is not None:
            temp.close()
            Path(temp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
