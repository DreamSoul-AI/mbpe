"""Standalone streaming decoder for this study's 32x32 HV-only RGB8 files.

Only Python's standard library is required. read_archive(stream) yields HWC RGB8
bytes. EOF between complete frames is legal. There is no archive checksum.
"""

import struct

SIZE=3072
ORDER=tuple(96*y+3*x+c for by in range(0,32,2) for bx in range(0,32,2)
            for y in (by,by+1) for x in (bx,bx+1) for c in range(3))


def take(src,n):
    data=src.read(n)
    if len(data)!=n:
        raise ValueError('truncated record')
    return data


def book(src,kind):
    if struct.unpack('<HH',take(src,4))!=(256,1024):
        raise ValueError('unexpected table size')
    refs=list(struct.iter_unpack('<HH',take(src,4096)))
    axes=int.from_bytes(take(src,128),'little')
    # (height, width, first value, second value); squares are parse-only skips.
    data=[(1,1,k,None) for k in range(256)]
    distinct=set()
    skipped=0
    for i,(a,b) in enumerate(refs):
        axis=(axes>>i)&1
        if max(a,b)<256:
            entry=(1+axis,2-axis,a,b)
            if entry in distinct:
                raise ValueError('duplicate domino')
            distinct.add(entry)
            data.append(entry)
        else:
            if kind==b'DD01':
                if (axis,a,b)!=(0,65535,65535):
                    raise ValueError('invalid sentinel')
            else:
                if max(a,b)>=len(data):
                    raise ValueError('unbound rule')
                if any(not data[v] or data[v][:2]!=(2-axis,1+axis) for v in (a,b)):
                    raise ValueError('not a square')
            data.append(None)
            skipped+=1
    if skipped!=15 or sum(h==1 for h,w,a,b in distinct)!=784 or len(distinct)!=1009:
        raise ValueError('wrong number of allowed directions')
    return data


def unpack_hv(codes,count,table):
    cells=[None]*SIZE
    at=0
    # Little-endian 11-bit stream. Read only the three bytes that contain each code.
    for j in range(count):
        offset,shift=divmod(11*j,8)
        token=(int.from_bytes(codes[offset:offset+3],'little')>>shift)&2047
        if token>=len(table) or table[token] is None:
            raise ValueError('unused class')
        while at<SIZE and cells[ORDER[at]] is not None:
            at+=1
        if at==SIZE:
            raise ValueError('past end')
        first=ORDER[at]
        h,w,a,b=table[token]
        cells[first]=a
        if b is not None:
            if first//96+h>32 or first//3%32+w>32:
                raise ValueError('outside')
            other=first+(96 if h==2 else 3)
            if cells[other] is not None:
                raise ValueError('overlap')
            cells[other]=b
    if None in cells:
        raise ValueError('unfilled')
    if (11*count)%8 and codes[-1]>>((11*count)%8):
        raise ValueError('dirty tail')
    return bytearray(cells)


def inverse_med(residual):
    # Reconstruct in pixel raster order, independent of token boundaries.
    cells=bytearray(SIZE)
    for j,z in enumerate(residual):
        y,x=j//96,(j//3)%32
        predictor=0
        if x:
            predictor=cells[j-3]
            if y:
                up=cells[j-96]
                predictor=sorted((predictor,up,predictor+up-cells[j-99]))[1]
        cells[j]=(predictor+z)%256
    for j in range(0,SIZE,3):
        g,r,b=cells[j:j+3]
        cells[j:j+3]=bytes(((g+r)%256,g,(b+g)%256))
    return cells


def read_archive(stream):
    tag=take(stream,4)
    table=None
    if tag in (b'RD01',b'DD01'):
        table=book(stream,tag)
        tag=b'R2D1' if tag==b'RD01' else b'M2D1'
        current=take(stream,4)
    elif tag in (b'RGB1',b'MED1'):
        current=tag
    else:
        raise ValueError('need a dictionary or literal format')
    while current:
        if current!=tag:
            raise ValueError('unexpected tag')
        h,w,flag,bits,n=struct.unpack('<HHBBI',take(stream,10))
        if (h,w,flag)!=(32,32,0):
            raise ValueError('geometry')
        if table:
            if bits!=11 or not 1536<=n<=SIZE:
                raise ValueError('pair dimensions')
            values=unpack_hv(take(stream,(11*n+7)//8),n,table)
        else:
            if bits!=8 or n!=SIZE:
                raise ValueError('literal dimensions')
            values=bytearray(SIZE)
            for j,v in zip(ORDER,take(stream,n),strict=True):
                values[j]=v
        if tag in (b'M2D1',b'MED1'):
            values=inverse_med(values)
        yield bytes(values)
        current=stream.read(4)
