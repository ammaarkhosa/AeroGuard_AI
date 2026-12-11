"""Acquire only the verified PHM08 training member. Never unpack arbitrary paths."""
import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
from hashlib import sha256

from aeroguard.data import RAW, TRAIN_HASH, digest, load_benchmark

NASA = "https://data.nasa.gov/docs/legacy/Challenge_Data.zip"
MIRROR = "https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/PHM08/train.txt"
ARCHIVE_HASH = "59bedd0ffcb33b4ab89dca84d24856c6e7c801b8ba32b0579a98384b544c9f53"


def acquire(source, archive):
    if archive:
        data = Path(archive).read_bytes()
    else:
        with urlopen(source, timeout=90) as response:
            if response.status != 200 or response.headers.get_content_type() == "text/html":
                raise ValueError("Expected a successful data download.")
            data = response.read(32_000_001)
    if len(data) > 32_000_000:
        raise ValueError("Download exceeds the size limit.")
    if source == NASA:
        if sha256(data).hexdigest() != ARCHIVE_HASH:
            raise ValueError("Official archive checksum differs from the verified release.")
        with ZipFile(BytesIO(data)) as z:
            member = z.getinfo("train.txt")
            if member.file_size > 20_000_000:
                raise ValueError("Unexpected training member size.")
            data = z.read(member)
    if sha256(data).hexdigest() != TRAIN_HASH:
        raise ValueError("Training checksum mismatch.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Previously downloaded official ZIP")
    args = parser.parse_args()
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists():
        load_benchmark()
        print("Verified existing PHM08 training file", digest(RAW))
        return
    for source in ([NASA] if args.archive else [NASA, MIRROR]):
        try:
            data = acquire(source, args.archive)
            break
        except (OSError, ValueError) as exc:
            print(f"{source}: {exc}")
    else:
        raise SystemExit("Place the official train.txt in data/raw, or pass --archive.")
    with NamedTemporaryFile(dir=RAW.parent, delete=False) as temp:
        temp.write(data)
    staged = Path(temp.name)
    try:
        frame = load_benchmark(staged)
        staged.replace(RAW)
    finally:
        staged.unlink(missing_ok=True)
    record = dict(source=source, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                  sha256=TRAIN_HASH, rows=len(frame), engines=frame.engine_id.nunique())
    (RAW.parent / "provenance.json").write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    main()
