"""A single 8x8 reset control, actual literal RGB anchors plus arithmetic residuals."""
from hashlib import sha256
from pathlib import Path
import zlib
import numpy as np

from cifar10_joint_propagation import (ARMS, AMP, POS, ROLES, X, Y, arrays, codec, domain,
    encode, guard, read, save, sha, source)


def tiles(a,k):
    return a.reshape(-1,32//k,k,32//k,k,3).transpose(0,1,3,2,4,5).reshape(-1,k,k,3)


def untile(a,k):
    return a.reshape(-1,32//k,32//k,k,k,3).transpose(0,1,3,2,4,5).reshape(-1,32,32,3)


def prepare(images,k,arm,w):
    parts = tiles(images,k)
    t,_ = encode(parts,arm,w)
    t[:,:,0] = parts[:,:,0]  # actual RGB bytes in place of transformed anchors
    g = parts[...,1].astype(int)
    d = g[:,:-1,:-1]
    strong = np.maximum(abs(g[:,1:,:-1]-d),abs(g[:,:-1,1:]-d))>=16
    group = np.zeros(t.shape[:-1],int)
    group[:,1:,1:] = 1+strong
    ctx = group[...,None]+3*np.arange(3)
    return untile(t,k),untile(ctx,k)


def inverse(t,k,arm,w):
    # Batched over tiles. Literal RGB is converted only at each tile's first column.
    z = tiles(t,k)
    p = np.empty_like(z,dtype=np.int32)
    p[:,:,0] = domain(z[:,:,:1],arm)[:,:,0]
    weights = np.split(w.astype(np.int32),[6,13])
    for y in range(k):
        for x in range(1,k):
            l = p[:,y,x-1]
            if y:
                d,u = p[:,y-1,x-1],p[:,y-1,x]
            for c,wc in enumerate(weights):
                pred = l[:,c]
                if y:
                    if arm=='med':
                        pred = np.clip(pred+u[:,c]-d[:,c],np.minimum(pred,u[:,c]),np.maximum(pred,u[:,c]))
                    else:
                        feats = np.concatenate((u-l,d-l,p[:,y,x,:c]-l[:,:c]),-1)
                        pred = pred+(feats@wc+512)//1024
                v = (pred+z[:,y,x,c])&255
                if arm=='joint' and c:
                    g = p[:,y,x,0]
                    v = ((g+v)&255)-g
                p[:,y,x,c] = v
    g,r,b = untile(p,k).transpose(3,0,1,2)
    return np.stack([r+g,g,b+g],-1).astype(np.uint8)


class Reader:
    vocab = 256

    def __init__(self,arm,k,freq,anchor):
        self.cdf = self
        self.rows = np.pad(freq.cumsum(1),((0,0),(1,0))).tolist()
        self.clock = [(at//3,c) for at,c,_,_ in codec.CLOCK if (at//3)%k]
        self.cursor = 0
        self.green = np.full((32,32),-1,int)
        self.green[:,::k] = anchor.reshape(32,-1,3)[:,:,1]
        self.prev = None
        self.arm,self.k = arm,k
        self.history = []

    def __getitem__(self,previous):
        if self.prev is not None:
            y,x,pred = self.prev
            self.green[y,x] = (pred+int(previous))&255
            self.prev = None
        p,c = self.clock[self.cursor]
        self.cursor += 1
        y,x = divmod(p,32)
        a = self.green
        l = int(a[y,x-1])
        assert l>=0
        pred = l
        tag = 0
        if y%self.k:
            u,d = int(a[y-1,x]),int(a[y-1,x-1])
            assert min(u,d)>=0
            tag = 1+int(max(abs(u-d),abs(l-d))>=16)
            pred = min(max(l,u),max(min(l,u),l+u-d))
        if not c:
            self.prev = (y,x,pred)
        self.history.append(3*c+tag)
        return self.rows[3*c+tag]


class JointReader(Reader):
    """Joint G depends also on both decoded color differences of earlier pixels."""
    def __init__(self,arm,k,freq,anchor,w):
        super().__init__(arm,k,freq,anchor)
        self.hist = np.zeros((32,32,3),np.int32)
        self.hist[:,::k] = domain(anchor.reshape(1,32,-1,3),arm)[0]
        self.hist = self.hist.reshape(-1,3).tolist()
        self.weights = [x.tolist() for x in np.split(w,[6,13])]

    def __getitem__(self,previous):
        a = self.hist
        if self.prev is not None:
            p,c,pred = self.prev
            v = (pred+int(previous))&255
            if c:
                v = ((v+a[p][0])&255)-a[p][0]
            a[p][c] = v
        p,c = self.clock[self.cursor]
        self.cursor += 1
        l = a[p-1]
        pred = l[c]
        tag = 0
        if p//32%self.k:
            u,d = a[p-32],a[p-33]
            tag = 1+int(max(abs(u[0]-d[0]),abs(l[0]-d[0]))>=16)
            coeff = self.weights[c]
            z = sum((u[j]-l[j])*coeff[j]+(d[j]-l[j])*coeff[j+3] for j in range(3))
            z += sum((a[p][j]-l[j])*coeff[6+j] for j in range(c))
            pred += (z+512)//1024
        self.prev = (p,c,pred)
        self.history.append(3*c+tag)
        return self.rows[3*c+tag]


def reader(arm,k,freq,anchor,w):
    return Reader(arm,k,freq,anchor) if arm=='med' else JointReader(arm,k,freq,anchor,w)


def side(arm,k,images,w):
    t,ctx = prepare(images,k,arm,w)
    n = np.zeros((9,256),int)
    mask = X%k!=0
    np.add.at(n,(ctx[:,mask],t[:,mask]),1)
    assert n.sum()==len(images)*(3072-3072//k)
    freq = codec.frequency(n)
    params = w.tobytes() if arm=='joint' else b''
    compressed = zlib.compress(freq.astype('<u2').tobytes(),9)
    return codec.SIDE.pack(b'JRS1',ARMS.index(arm),k,9,len(params),len(compressed))+params+compressed


def unpack(blob):
    magic,i,k,n,size,length = codec.SIDE.unpack_from(blob)
    d = codec.SIDE.size
    if (magic!=b'JRS1' or i>=2 or k not in (8,32) or n!=9 or size!=42*i
            or d+size+length!=len(blob)):
        raise ValueError('Illegal model header')
    freq = np.frombuffer(zlib.decompress(blob[d+size:]),'<u2').reshape(9,256)
    if (freq==0).any() or not (freq.sum(1)==65536).all():
        raise ValueError('Invalid integer model')
    w = np.frombuffer(blob[d:d+size],'<i2') if size else np.zeros(21,np.int16)
    return ARMS[i],k,freq,w


def residual_order(k):
    return np.array([at for at,_,_,_ in codec.CLOCK if (at//3)%k])


def decode_packet(frame,blob):
    magic,i,k,h,b,bits,size,key,crc = codec.FRAME.unpack_from(frame)
    arm,edge,freq,w = unpack(blob)
    if (magic!=b'JRF1' or ARMS.index(arm)!=i or k!=edge or h!=32 or b!=32
            or size!=3072//k or sha256(blob).digest()!=key or not bits
            or len(frame)!=codec.FRAME.size+size+(bits+7)//8 or frame[-1]&((1<<(-bits%8))-1)):
        raise ValueError('Bad packet')
    anchor = np.frombuffer(frame,np.uint8,count=size,offset=codec.FRAME.size)
    clock = reader(arm,k,freq,anchor,w)
    data,_ = codec.wire.ac.arithmetic_decode(frame[codec.FRAME.size+size:],clock,codec.WORDS,3072-size)
    t = np.empty((1,32,32,3),np.uint8)
    t[0,:,::k] = anchor.reshape(32,-1,3)
    t.ravel()[residual_order(k)] = np.frombuffer(data,np.uint8)
    image = inverse(t,k,arm,w)[0]
    if zlib.crc32(image.tobytes())!=crc:
        raise ValueError('Bad pixel CRC')
    return image,clock.history


def panel(out,images,arm,k,blob):
    name = f'{arm}{k}'
    _,_,freq,w = unpack(blob)
    t,ctx = prepare(images,k,arm,w)
    np.testing.assert_array_equal(inverse(t,k,arm,w),images)
    order = residual_order(k)
    rows = []
    for j,img in enumerate(images):
        anchor = t[j,:,::k].flatten()
        ids = t[j].ravel()[order]
        clock = reader(arm,k,freq,anchor,w)
        payload,bits = codec.wire.ac.arithmetic_encode(ids,clock)
        np.testing.assert_array_equal(clock.history,ctx[j].ravel()[order])
        packet = codec.FRAME.pack(b'JRF1',ARMS.index(arm),k,32,32,bits,len(anchor),
            sha256(blob).digest(),zlib.crc32(img.tobytes()))+anchor.tobytes()+payload
        path = out/f'{name}-{j:02}.frame'
        with path.open('xb') as f:
            f.write(packet)
        restored,history = decode_packet(path.read_bytes(),blob)
        np.testing.assert_array_equal(restored,img)
        np.testing.assert_array_equal(clock.history,history)
        rows.append(dict(anchor=len(anchor),payload=len(payload),bits=bits,total=path.stat().st_size,
                         file=sha(path),rgb=sha256(img.tobytes()).hexdigest()))
    for malformed in (packet[:-1],packet+b'x',packet[:52]+bytes([packet[52]^1])+packet[53:]):
        try:
            decode_packet(malformed,blob)
        except ValueError:
            continue
        raise AssertionError('Fault accepted')
    totals = {s:sum(r[s] for r in rows) for s in ('anchor','payload','bits','total')}
    return dict(rows=rows,side=len(blob),one_side=len(blob)+totals['total'],**totals)


def isolation(images,arm,w):
    k = 8
    t,_ = prepare(images,k,arm,w)
    np.testing.assert_array_equal(inverse(t,k,arm,w),images)
    changed = np.repeat(t,len(POS)*2,0)
    y,x = np.tile(np.repeat(POS,2,axis=0),(len(images),1)).T
    idx = np.arange(len(y))
    c = (x%8==0).astype(int)  # physical G if literal RGB
    changed[idx,y,x,c] = (changed[idx,y,x,c].astype(int)+np.tile(AMP,len(images)*len(POS)))&255
    rgb = inverse(changed,k,arm,w)
    np.testing.assert_array_equal(prepare(rgb,k,arm,w)[0],changed)
    diff = abs(rgb.astype(int)-np.repeat(images,len(POS)*2,0))
    hit = diff.any(-1)
    assert hit[idx,y,x].all() and not np.any(hit&((X//8!=x[:,None,None]//8)|(Y//8!=y[:,None,None]//8)))
    far = (X+Y-x[:,None,None]-y[:,None,None])>=8
    v = np.stack([hit.sum((1,2)),(hit&far).sum((1,2)),(diff.sum(-1)*far).sum((1,2))/3072],1)
    return v.reshape(len(images),len(POS),2,3),rgb


def reset(out):
    assert read(out/'mechanism.json')['propagation']['reset']
    samples,w = source()
    folder = out/'reset'
    folder.mkdir()
    costs,checks = {},{}
    for arm in ARMS:
        for k in (32,8):
            guard()
            name = f'{arm}{k}'
            path = folder/(name+'.side')
            with path.open('xb') as f:
                f.write(side(arm,k,samples['fit_'+arm][0],w))
            costs[name] = panel(folder,samples['dev_'+arm][0],arm,k,path.read_bytes())
            print(name,costs[name]['one_side'],flush=True)
        for role in ROLES:
            guard()
            name = role+'_'+arm
            images = samples[name][0]
            stat,rgb = isolation(images,arm,w)
            arrays(folder,name,rgb=rgb,stat=stat)
            checks[name] = dict(n=len(rgb),mean=stat.mean((0,1)).tolist(),maximum=int(stat[...,0].max()))
    save(out/'reset.json',dict(costs=costs,checks=checks,source=sha(Path(__file__)),
         cost_gate=costs['joint8']['one_side']<=costs['med32']['one_side'],formal=False))
