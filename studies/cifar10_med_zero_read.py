"""ZR01 single-frame decoder. Only needs the standard library and the frame."""

import struct

HEADER = struct.Struct('<4sHHBBI')
ORDER = tuple(96*y+3*x+c for by in range(0,32,2) for bx in range(0,32,2)
              for y in (by,by+1) for x in (bx,bx+1) for c in range(3))


def restore(data):
    # Green first. The other two channels remain differences until the entire grid is recovered.
    for j,z in enumerate(data):
        pred=0
        if j//3%32:
            pred=data[j-3]
            if j>=96:
                above=data[j-96]
                pred=max(min(above,pred),min(max(above,pred),above+pred-data[j-99]))
        data[j]=(z+pred)&255
    for j in range(0,len(data),3):
        g,dr,db=data[j:j+3]
        data[j:j+3]=bytes(((g+dr)&255,g,(g+db)&255))
    return bytes(data)


def unpack(payload):
    grid=bytearray(3072)
    front=bytearray(96)
    after=bytearray(96)
    i=0
    for j in ORDER:
        r,c=divmod(j,96)
        x,ch=divmod(c,3)
        s=3*r+ch
        if x<front[s]:
            continue
        if x!=front[s] or i>=len(payload):
            raise ValueError('incomplete canvas')
        a=payload[i]
        i+=1
        if a:
            grid[j]=a
            front[s]+=1
            after[s]=0
        else:
            if after[s]:
                raise ValueError('split zero run')
            if i>=len(payload):
                raise ValueError('missing length')
            length=1+payload[i]
            i+=1
            if length>32-x:
                raise ValueError('past row')
            front[s]+=length
            after[s]=1
    if i!=len(payload) or min(front)!=32:
        raise ValueError('trailing action or open row')
    return grid


def read_frame(frame):
    if len(frame)<HEADER.size:
        raise ValueError('short header')
    tag,h,w,flags,bits,n=HEADER.unpack_from(frame)
    if (tag,h,w,flags,bits)!=(b'ZR01',32,32,0,8):
        raise ValueError('unsupported header')
    if not 192<=n<=4608 or len(frame)!=HEADER.size+n:
        raise ValueError('frame length')
    return restore(unpack(frame[HEADER.size:]))


if __name__=='__main__':
    import sys
    from pathlib import Path
    rgb=read_frame(Path(sys.argv[1]).read_bytes())
    with open(sys.argv[2],'xb') as f:
        f.write(rgb)
