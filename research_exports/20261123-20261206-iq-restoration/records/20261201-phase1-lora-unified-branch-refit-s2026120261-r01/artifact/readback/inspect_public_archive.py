
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from io import RawIOBase
import re
from zipfile import ZipFile

url='https://zenodo.org/records/18558522/files/elc_data.zip?download=1'
def fetch(interval):
    return urlopen(Request(url,headers={'Range':interval,'Accept-Encoding':'identity','User-Agent':'Python-urllib/3'}),timeout=18)
with fetch('bytes=-65557') as res:
    print('RANGE',res.status,res.headers.get('Content-Range'),res.headers.get('Content-Length'),flush=True)
    if res.status != 206:
        raise RuntimeError('Archive host must provide byte ranges')
    tail=res.read()
    start,stop,size=map(int,re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',res.headers['Content-Range']).groups())
class ArchiveRanges(RawIOBase):
    def __init__(self):
        self.pos=0
    def seekable(self):
        return True
    def readable(self):
        return True
    def seek(self,n,origin=0):
        self.pos=(0,self.pos,size)[origin]+n
        return self.pos
    def tell(self):
        return self.pos
    def read(self,n=-1):
        left=self.pos
        right=size if n<0 else min(size,left+n)
        if left>=right:
            return b''
        self.pos=right
        if left>=start:
            return tail[left-start:right-start]
        if right-left>4*1024**2:
            raise RuntimeError('This inspection only reads archive indexes')
        with fetch(f'bytes={left}-{right-1}') as res:
            if res.status!=206 or res.headers.get('Content-Range')!=f'bytes {left}-{right-1}/{size}':
                raise RuntimeError('Archive host did not honor the requested byte range')
            return res.read()
with ZipFile(ArchiveRanges()) as data:
    records=[(a.filename,a.file_size) for a in data.infolist() if any(k in a.filename.lower() for k in ('lora','rtl_5','multiple_receiver','manifest','readme'))]
    print('MEMBERS',len(data.infolist()),'SELECTED',len(records),flush=True)
    for row in records[:24]:
        print(row,flush=True)
