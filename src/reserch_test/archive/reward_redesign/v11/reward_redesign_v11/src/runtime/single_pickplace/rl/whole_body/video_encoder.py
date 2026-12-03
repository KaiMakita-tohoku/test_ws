"""FFmpeg-only PNG-pipe encoder; no GUI, Qt, display server or project assets."""
import os,re,shutil,subprocess
from pathlib import Path
import numpy as np

def encode_ffmpeg(frames,output,fps):
    if not frames or not np.isfinite(fps) or fps<=0:
        raise ValueError('frames and positive fps required')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    executable=os.environ.get('PLANAR_FFMPEG_EXE') or shutil.which('ffmpeg')
    if not executable:
        import imageio_ffmpeg
        executable=imageio_ffmpeg.get_ffmpeg_exe()
    command=[str(executable),'-hide_banner','-loglevel','error','-nostdin',
        '-f','image2pipe','-vcodec','png','-framerate',str(float(fps)),'-i','pipe:0',
        '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
        '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-movflags','+faststart',str(output)]
    # Includes repeated terminal frames, preserving every presentation timestamp.
    cache={}
    images=[]
    for frame in frames:
        key=str(frame)
        if key not in cache:cache[key]=Path(frame).read_bytes()
        images.append(cache[key])
    result=subprocess.run(command,input=b''.join(images),capture_output=True,timeout=120)
    if result.returncode:
        raise RuntimeError('FFmpeg encode failed: '+result.stderr.decode('utf-8','replace'))
    if not output.is_file() or output.stat().st_size==0:raise RuntimeError('Empty video')
    # Independently decode the MP4 to count actual frames; do not trust input count.
    decoded=subprocess.run([str(executable),'-hide_banner','-loglevel','error','-nostdin',
        '-i',str(output),'-map','0:v:0','-progress','pipe:1','-nostats','-f','null','-'],
        capture_output=True,text=True,timeout=120)
    if decoded.returncode:raise RuntimeError('FFmpeg decode verification failed: '+decoded.stderr)
    counts=re.findall(r'^frame=\s*(\d+)\s*$',decoded.stdout,re.MULTILINE)
    if not counts:raise RuntimeError('FFmpeg did not report a decoded frame count')
    count=int(counts[-1])
    if count!=len(frames):raise RuntimeError(f'Video frame mismatch: {count} != {len(frames)}')
    return {'frames':count,'fps':float(fps),'expected_duration_s':len(frames)/fps,
        'actual_duration_s':count/fps,'duration_basis':'verified decoded frames / output fps',
        'bytes':output.stat().st_size,'codec':'H.264 / MPEG-4 container','backend':'FFmpeg/libx264'}
