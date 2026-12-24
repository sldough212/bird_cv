"""Copy a sample of ``birds 1,2/{date}/{hour}/{minute}.mp4`` as ``B1,B2/{date}_{hour}_{minute}.mp4``.

Standard library only, so it can be piped to a cluster's Python::

    ssh HOST 'python3 - "SOURCE" "OUTPUT"' < bird_cv/preprocessing/copy_sample.py
"""

import argparse
import shutil
from pathlib import Path


def copy_sample(source: Path, output: Path, per_camera: int) -> None:
    """Copy one midnight-to-6-am video from each of ``per_camera`` hours per camera.

    The hours are spread evenly over the season, leaving out its very first and
    last ones, when cameras are being set up or taken down.

    Date folders keep their ``am``/``pm`` suffix in the name, so no two videos
    of a camera share one. The originals are only read.
    """
    output.mkdir(parents=True)
    for camera in sorted(source.glob("birds *")):
        birds = camera.name[len("birds ") :].split(",")
        copies = output / ",".join("B" + bird.strip() for bird in birds)
        copies.mkdir()
        hours = sorted(h for h in camera.glob("*/*/") if int(h.name) < 6)
        step = len(hours) / per_camera
        for hour in (hours[int((i + 0.5) * step)] for i in range(per_camera)):
            videos = sorted(v for v in hour.glob("[!.]*.mp4") if v.stat().st_size)
            if not videos:
                print(f"WARNING: no videos in {hour}")
                continue
            video = videos[len(videos) // 2]
            name = f"{hour.parent.name}_{hour.name}_{video.name}"
            shutil.copy2(video, copies / name)
        print(f"{copies.name}: {len(list(copies.iterdir()))} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new folder to create")
    parser.add_argument("--per-camera", type=int, default=10)
    args = parser.parse_args()
    copy_sample(args.source, args.output, args.per_camera)
