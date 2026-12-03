import os
from pathlib import Path
import numpy as np
_QT_APP=None

def encode_qt(frames,output,fps):
    """Encode PNG paths (duplicates allowed) with real presentation timestamps."""
    if not frames or not np.isfinite(fps) or fps<=0:raise ValueError('frames and positive fps required')
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    from PySide6.QtCore import QEventLoop,QTimer,QUrl
    from PySide6.QtGui import QGuiApplication,QImage
    from PySide6.QtMultimedia import QMediaCaptureSession,QVideoFrameInput,QMediaRecorder,QMediaFormat,QVideoFrame
    global _QT_APP
    _QT_APP=QGuiApplication.instance() or QGuiApplication([]);app=_QT_APP
    loop=QEventLoop();session=QMediaCaptureSession();source=QVideoFrameInput();recorder=QMediaRecorder()
    session.setVideoFrameInput(source);session.setRecorder(recorder)
    fmt=QMediaFormat();fmt.setFileFormat(QMediaFormat.FileFormat.MPEG4);fmt.setVideoCodec(QMediaFormat.VideoCodec.H264)
    recorder.setMediaFormat(fmt);recorder.setOutputLocation(QUrl.fromLocalFile(str(Path(output).resolve())))
    image=QImage(str(frames[0]));recorder.setVideoResolution(image.size());recorder.setVideoFrameRate(float(fps))
    recorder.setQuality(QMediaRecorder.Quality.HighQuality);recorder.setAutoStop(True)
    state={'index':0,'busy':False,'eof':False,'errors':[]}
    def fail(message):state['errors'].append(str(message));recorder.stop();loop.quit()
    def feed():
        if state['busy'] or state['eof']:return
        state['busy']=True
        try:
            # Hardware encoders can accept a burst yet drop queued frames.
            # Submit at most one frame per wall-clock frame period so accepted
            # input is not mistaken for a fully encoded movie.
            if state['index']<len(frames):
                i=state['index'];image=QImage(str(frames[i]))
                if image.isNull():raise RuntimeError('Cannot read frame '+str(frames[i]))
                frame=QVideoFrame(image);frame.setStartTime(round(i*1e6/fps));frame.setEndTime(round((i+1)*1e6/fps))
                if not source.sendVideoFrame(frame):return
                state['index']+=1
                return
            if source.sendVideoFrame(QVideoFrame()):state['eof']=True;pacer.stop()
        except Exception as exc:fail(exc)
        finally:state['busy']=False
    pacer=QTimer();pacer.setInterval(max(1,int(np.ceil(1000/fps))));pacer.timeout.connect(feed)
    def changed(status):
        if status==QMediaRecorder.RecorderState.RecordingState:pacer.start();QTimer.singleShot(0,feed)
        elif status==QMediaRecorder.RecorderState.StoppedState and state['index']>0:loop.quit()
    recorder.recorderStateChanged.connect(changed)
    recorder.errorOccurred.connect(lambda error,message:fail(message))
    timer=QTimer();timer.setSingleShot(True);timer.timeout.connect(lambda:fail('Encoding timeout'));timer.start(max(60000,round(len(frames)/fps*3000+10000)))
    recorder.record();loop.exec();timer.stop();pacer.stop()
    if state['errors'] or state['index']!=len(frames):raise RuntimeError(str(state))
    path=Path(output)
    if not path.exists() or path.stat().st_size<1000:raise RuntimeError('MP4 was not produced')
    # Validate the muxed file, not just the number of accepted input frames.
    from PySide6.QtMultimedia import QMediaPlayer,QVideoSink
    player=QMediaPlayer();sink=QVideoSink();player.setVideoOutput(sink);probe_loop=QEventLoop();actual={}
    def duration_changed(duration):
        if duration>0:actual['duration_s']=duration/1000;probe_loop.quit()
    player.durationChanged.connect(duration_changed)
    probe_timer=QTimer();probe_timer.setSingleShot(True);probe_timer.timeout.connect(probe_loop.quit);probe_timer.start(10000)
    player.setSource(QUrl.fromLocalFile(str(path.resolve())));player.play();probe_loop.exec();player.stop();probe_timer.stop()
    expected=len(frames)/fps;duration=actual.get('duration_s',0.)
    if abs(duration-expected)>max(.1,2/fps):raise RuntimeError(f'MP4 duration mismatch: expected {expected:.3f}s, got {duration:.3f}s')
    return {'frames':len(frames),'fps':fps,'expected_duration_s':expected,'actual_duration_s':duration,'bytes':path.stat().st_size,'codec':'H.264 / MPEG-4 container','backend':'PySide6 Qt FFmpeg'}
