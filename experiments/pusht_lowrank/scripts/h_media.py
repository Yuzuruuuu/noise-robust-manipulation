"""Task-local FFmpeg entry point using the already-installed, version-pinned imageio binary."""
import os
from pathlib import Path
import subprocess
import imageio_ffmpeg
from .common import EXP,sha256


def configure_media():
    binary=Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not binary.is_file():raise FileNotFoundError(binary)
    folder=EXP/'tools/H_bin';folder.mkdir(parents=True,exist_ok=True)
    link=folder/'ffmpeg'
    try:link.symlink_to(binary)
    except FileExistsError:assert link.resolve()==binary,'Existing task FFmpeg points elsewhere'
    os.environ['PATH']=str(folder)+os.pathsep+os.environ.get('PATH','')
    version=subprocess.check_output([str(link),'-version'],text=True).splitlines()[0]
    return dict(binary=str(binary),sha256=sha256(binary),version=version)
