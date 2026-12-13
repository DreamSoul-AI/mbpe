"""Integer neighbor predictor and prefix-only 256-way range coding for CIFAR RGB8."""
from hashlib import sha256
import zlib

import numpy as np

from cifar10_med_local_bias import (CLOCK, FRAME, SHAPE, SIDE, WIDTH, WORDS, colors,
                                     frequency, med, rgb8, wire)

ARMS = ('raw','green','med','joint')
SCALE = 1024
SIZE = (6,7,8)


def signed_plane(image):
    if image.shape!=SHAPE or image.dtype!=np.uint8:
        raise ValueError('Expected 32x32 RGB8')
    red,green,blue = image.astype(np.int64).transpose(2,0,1)
    return np.stack((green,red-green,blue-green),axis=-1)


def design(p,c):
    left = p[1:,:-1]
    return np.concatenate((p[:-1,1:]-left,p[:-1,:-1]-left,
                           (p[1:,1:]-left)[:,:,:c]),axis=-1)


def coefficients(fit):
    # Integer sufficient statistics. Only this fit-time solve uses real arithmetic.
    matrices = [np.eye(n,dtype=np.int64)*1024 for n in SIZE]
    rhs = [np.zeros(n,dtype=np.int64) for n in SIZE]
    for image in fit:
        plane = signed_plane(image)
        for c,n in enumerate(SIZE):
            x = design(plane,c).reshape(-1,n)
            y = (plane[1:,1:,c]-plane[1:,:-1,c]).ravel()
            matrices[c] += x.T@x
            rhs[c] += x.T@y
    w = np.concatenate([np.rint(np.linalg.solve(a,b)*SCALE) for a,b in zip(matrices,rhs,strict=True)])
    if not np.isfinite(w).all() or w.min()<-32768 or w.max()>32767:
        raise ValueError('Fixed-point coefficient overflow')
    return w.astype('<i2')


def contexts(image):
    green = image[:,:,1].astype(np.int32)
    bucket = np.zeros((32,32),np.int32)
    bucket[0,1:] = 1
    anchor = green[:-1,:-1]
    strength = np.maximum(abs(green[1:,:-1]-anchor),abs(green[:-1,1:]-anchor))
    bucket[1:,1:] = 2+(strength>=16)
    return med.scan(bucket[:,:,None]+4*np.arange(3))


def encode(image,arm,w):
    if arm=='raw':
        return med.scan(image)
    if arm=='green':
        return med.scan(colors(image))
    if arm=='med':
        return med.scan(med.residual(image,'med'))
    if arm!='joint' or w.shape!=(21,):
        raise ValueError('Unknown predictor or coefficient layout')
    p = signed_plane(image)
    pred = np.zeros_like(p)
    pred[:,1:] = p[:,:-1]
    for c,wc in enumerate(np.split(w,[6,13])):
        pred[1:,1:,c] += (design(p,c)@wc.astype(np.int64)+512)//SCALE
    return med.scan(((p-pred)&255).astype(np.uint8))


def table(images,arm,w):
    counts = np.zeros((12,256),np.int64)
    for image in images:
        np.add.at(counts,(contexts(image),encode(image,arm,w)),1)
    assert counts.sum()==WIDTH*len(images)
    return frequency(counts)


def side(arm,freq,w):
    data = zlib.compress(freq.astype('<u2').tobytes(),9)
    params = w.astype('<i2').tobytes() if arm=='joint' else b''
    return SIDE.pack(b'JPS1',ARMS.index(arm),0,12,len(params),len(data))+params+data


def unpack(buf):
    if len(buf)<SIDE.size:
        raise ValueError('Short side')
    magic,kind,flag,n,k,size = SIDE.unpack_from(buf)
    if (magic!=b'JPS1' or kind>=len(ARMS) or flag!=0 or n!=12 or
            k!=(42 if kind==3 else 0) or len(buf)!=SIDE.size+k+size):
        raise ValueError('Invalid side layout')
    w = np.frombuffer(buf[SIDE.size:SIDE.size+k],dtype='<i2')
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(buf[SIDE.size+k:],12*256*2+1)
    except zlib.error as exc:
        raise ValueError('Corrupt side') from exc
    if len(raw)!=6144 or not decoder.eof or decoder.unused_data:
        raise ValueError('Frequency size or termination mismatch')
    freq = np.frombuffer(raw,dtype='<u2').reshape(12,256)
    if np.any(freq==0) or np.any(freq.sum(1)!=wire.TOTAL):
        raise ValueError('Invalid frequency')
    return ARMS[kind],freq,w


class Reader:
    """Only the previous decoded symbol enters the CDF callback."""
    vocab = 256

    def __init__(self,arm,freq,w):
        self.cdf = self
        self.rows = np.pad(np.cumsum(freq,axis=1,dtype=np.int64),((0,0),(1,0))).tolist()
        self.arm = arm
        self.weights = [a.tolist() for a in np.split(w,[6,13])] if arm=='joint' else ()
        self.grid = [0]*WIDTH
        self.cursor = 0
        self.history = []
        self.pending = None

    def commit(self,symbol):
        if self.pending is None or not 0<=symbol<256:
            raise ValueError('Missing prediction or invalid residual')
        at,c,pred = self.pending
        t = (pred+int(symbol))&255
        if c and self.arm=='joint':
            g = self.grid[at-c]
            t = ((g+t)&255)-g
        self.grid[at] = t
        self.pending = None

    def __getitem__(self,previous):
        if self.cursor>=WIDTH:
            raise ValueError('Excess input')
        if self.cursor:
            self.commit(previous)
        elif previous!=256:
            raise ValueError('BOS missing')
        at,c,left,up = CLOCK[self.cursor]
        self.cursor += 1
        a = self.grid
        p = at-c
        pred = 0
        group = 0
        if left:
            group = 1
            if self.arm in ('med','joint'):
                pred = a[at-3]
            if up:
                g = p+int(self.arm=='raw')
                group = 2+int(max(abs(a[g-3]-a[g-99]),abs(a[g-96]-a[g-99]))>=16)
                if self.arm=='med':
                    u = a[at-96]
                    pred = min(max(pred,u),max(min(pred,u),pred+u-a[at-99]))
                elif self.arm=='joint':
                    weights = self.weights[c]
                    correction = 0
                    for j in range(3):
                        l = a[p-3+j]
                        correction += weights[j]*(a[p-96+j]-l)+weights[3+j]*(a[p-99+j]-l)
                    for j in range(c):
                        correction += weights[6+j]*(a[p+j]-a[p-3+j])
                    pred += (correction+512)//1024
        self.pending = at,c,pred
        self.history.append(4*c+group)
        return self.rows[self.history[-1]]

    def finish(self,last):
        if self.cursor!=WIDTH:
            raise ValueError('Incomplete image')
        self.commit(last)
        values = np.asarray(self.grid,np.int32).reshape(SHAPE).astype(np.uint8)
        return values if self.arm=='raw' else rgb8(values)


def restore(ids,model):
    if ids.shape!=(WIDTH,) or ids.dtype!=np.uint8:
        raise ValueError('Expected 3072 byte symbols')
    reader = Reader(*model)
    last = 256
    for t in ids:
        reader[last]
        last = int(t)
    return reader.finish(last)


def frame(arm,blob,payload,bits,image,embed):
    data = blob if embed else b''
    return FRAME.pack(b'JPF1',ARMS.index(arm),0,32,32,bits,len(data),
                      sha256(blob).digest(),zlib.crc32(image.tobytes()))+data+payload


def decode(buf,external=None):
    if len(buf)<FRAME.size:
        raise ValueError('Short frame')
    magic,kind,flag,h,w,bits,size,key,crc = FRAME.unpack_from(buf)
    blob = buf[FRAME.size:FRAME.size+size] if size else external
    payload = buf[FRAME.size+size:]
    if ((magic,flag,h,w)!=(b'JPF1',0,32,32) or not bits or len(payload)!=(bits+7)//8 or
            not blob or sha256(blob).digest()!=key or payload[-1]&((1<<((-bits)%8))-1)):
        raise ValueError('Frame binding, shape, bit length or padding invalid')
    model = unpack(blob)
    if kind!=ARMS.index(model[0]):
        raise ValueError('Side mismatch')
    reader = Reader(*model)
    raw,ids = wire.ac.arithmetic_decode(payload,reader,WORDS,WIDTH)
    image = reader.finish(ids[-1])
    if zlib.crc32(image.tobytes())!=crc:
        raise ValueError('Pixel CRC mismatch')
    return image,np.frombuffer(raw,np.uint8),np.asarray(reader.history)
