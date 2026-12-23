"""Read-only verification, then run the local experiment in this Python process."""
from pathlib import Path
import hashlib,json,os,sys,shutil,traceback
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
class Log:
    def __init__(self,stream,file):
        self.stream=stream;self.file=file
    def write(self,t):
        self.stream.write(t);self.file.write(t);self.flush()
    def flush(self):
        self.stream.flush();self.file.flush()
def check():
    m=json.loads(Path('MANIFEST.json').read_text('utf8'))
    assert len(m)>=7
    for f,h in m.items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise ValueError('File mismatch '+f)
    print('Verified',len(m),'files.')
    if '--verify' in sys.argv:return
    if os.name=='nt':
        import msvcrt
        handle=Path('.session.lock').open('a+b')
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('An experiment is already running.')
    print('Python',sys.executable)
    if shutil.disk_usage(HERE).free<2*2**30 and '--pack' not in sys.argv:raise OSError('Need 2 GiB for work files and results.')
    import train
    if '--pack' not in sys.argv and '--test-dir' not in sys.argv:
        assert sys.version_info[:2]==(3,12) and train.torch.__version__.split('+')[0]=='2.11.0'
    train.main()
if __name__=='__main__':
    f=Path('DATAMUSIC.log').open('a',encoding='utf8')
    sys.stdout=Log(sys.stdout,f);sys.stderr=Log(sys.stderr,f)
    try:check()
    except BaseException:
        traceback.print_exc()
        print('Keep work and check DATAMUSIC.log.')
        sys.exit(1)
