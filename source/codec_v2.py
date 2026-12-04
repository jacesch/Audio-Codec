"""EAC2: compact Rice coding and optional attack-aware pre-echo control.

Educational AAC-style only. Uses the unchanged EAC1 MDCT and quantizer candidates.
"""
import argparse
import struct
import zlib
from pathlib import Path
import numpy as np
import soundfile as sf
import codec as old

FS,N,NB,BANDS=old.FS,old.N,old.NB,old.BANDS
HEADER=old.HEADER
MIN_COMPACT=15  # ceil((16-bit useful-length + 25*4 zero-band flags)/8)

class Writer:
    def __init__(self): self.value=0; self.bits=0
    def put(self,value,bits):
        value=int(value)
        if bits<0 or value<0 or value>=1<<bits: raise ValueError('invalid bit word')
        self.value=(self.value<<bits)|value; self.bits+=bits
    def data(self): return (self.value<<(-self.bits%8)).to_bytes((self.bits+7)//8,'big')

class Reader:
    def __init__(self,data,bits):
        if bits<0 or bits>8*len(data): raise ValueError('invalid useful bit count')
        self.value=int.from_bytes(data,'big'); self.total=8*len(data); self.limit=bits; self.pos=0
    def get(self,bits):
        if bits<0 or self.pos+bits>self.limit: raise ValueError('truncated bit payload')
        result=(self.value>>(self.total-self.pos-bits))&((1<<bits)-1)
        self.pos+=bits
        return result

def zigzag(q): return np.where(q>=0,2*q,-2*q-1).astype(np.int64)

def entropy_choice(q,bits):
    """Exact raw versus Rice payload bit counts; parameters cost another 4 bits."""
    u=zigzag(q)
    ks=np.arange(15)
    costs=np.sum(u[:,None]>>ks[None,:],axis=0)+len(u)*(ks+1)
    k=int(np.argmin(costs))
    raw=len(q)*bits
    return (1,k,int(costs[k])+4) if int(costs[k])+4<raw else (0,0,raw)

def compact_candidates(frame):
    options=old.candidates(frame)
    for band in options:
        for k,(bits,step,q,error,_) in enumerate(band):
            cost=4 if bits==0 else 4+16+1+entropy_choice(q,bits)[2]
            band[k]=(bits,step,q,error,cost)
    return options

def allocate_compact(frame,allow,budget):
    opts=compact_candidates(frame)
    costs=np.array([[o[4] for o in b] for b in opts])
    errors=np.array([[o[3] for o in b] for b in opts])/np.maximum(allow[:,None],1e-30)
    rows=np.arange(NB); selected=np.zeros(NB,dtype=int)
    if budget<4*NB: raise ValueError('insufficient zero-band budget')
    lo,hi=0.,max(float(errors.max()),1.)
    for _ in range(48):
        mid=(lo+hi)/2
        trial=np.argmin(errors+mid*costs,axis=1)
        if int(costs[rows,trial].sum())>budget: lo=mid
        else: hi=mid; selected=trial
    spent=int(costs[rows,selected].sum())
    # Entropy costs need not increase with coefficient width. Search every
    # strictly lower-error alternative, including cheaper alternatives.
    while True:
        current_error=errors[rows,selected,None]
        current_cost=costs[rows,selected,None]
        delta=costs-current_cost
        reduction=current_error-errors
        feasible=(reduction>0)&(spent+delta<=budget)
        gain=np.where(feasible,reduction/np.maximum(delta,1),-np.inf)
        flat=int(np.argmax(gain))
        if not np.isfinite(gain.flat[flat]): break
        j,k=np.unravel_index(flat,gain.shape)
        spent+=int(delta[j,k]); selected[j]=k
    return [b[k] for b,k in zip(opts,selected)],spent

def pack_compact(options,size):
    w=Writer(); side=0; coeff=0
    for bits,step,q,_,_ in options:
        w.put(bits,4); side+=4
        if not bits: continue
        stepword=struct.unpack('<H',struct.pack('<e',step))[0]
        w.put(stepword,16)
        mode,k,_=entropy_choice(q,bits)
        w.put(mode,1); side+=17
        if mode:
            w.put(k,4); side+=4
            for value in zigzag(q):
                value=int(value); quotient=value>>k
                # Unary quotient = quotient ones followed by zero.
                w.put((1<<quotient)-1,quotient); w.put(0,1)
                w.put(value&((1<<k)-1),k)
                coeff+=quotient+1+k
        else:
            for value in q: w.put(int(value)&((1<<bits)-1),bits)
            coeff+=len(q)*bits
    if w.bits!=side+coeff or 16+w.bits>8*size: raise AssertionError('compact frame overflow')
    data=struct.pack('<H',w.bits)+w.data()
    return data+bytes(size-len(data)),dict(side_bits=side,coefficient_bits=coeff,
                                         framing_bits=16,padding_bits=8*size-16-w.bits)

def unpack_compact(frame):
    if len(frame)<MIN_COMPACT: raise ValueError('short compact frame')
    useful=struct.unpack_from('<H',frame)[0]
    r=Reader(frame[2:],useful)
    out=np.zeros(N); side=0; coeff=0
    for a,b in BANDS:
        bits=r.get(4); side+=4
        if bits==1: raise ValueError('illegal width')
        if not bits: continue
        step=struct.unpack('<e',struct.pack('<H',r.get(16)))[0]
        if not np.isfinite(step) or step<=0: raise ValueError('invalid scale')
        mode=r.get(1); side+=17
        if mode:
            k=r.get(4); side+=4
            if k>14: raise ValueError('invalid Rice parameter')
            for index in range(a,b):
                quotient=0
                while r.get(1):
                    quotient+=1
                    if quotient>65534: raise ValueError('invalid Rice quotient')
                value=(quotient<<k)|r.get(k)
                q=-(value//2)-1 if value&1 else value//2
                if abs(q)>2**(bits-1)-1: raise ValueError('Rice value exceeds width')
                out[index]=q*step; coeff+=quotient+1+k
        else:
            for index in range(a,b):
                q=r.get(bits)
                if q>=1<<(bits-1): q-=1<<bits
                out[index]=q*step
            coeff+=(b-a)*bits
    if r.pos!=useful: raise ValueError('unexpected useful bits')
    trailing=8*(len(frame)-2)-useful
    if trailing and (r.value&((1<<trailing)-1)): raise ValueError('nonzero padding')
    return out,dict(side_bits=side,coefficient_bits=coeff,framing_bits=16,
                    padding_bits=8*len(frame)-16-useful)

def unpack_raw(frame):
    if len(frame)<old.SIDE: raise ValueError('short raw frame')
    c=np.zeros(N); r=Reader(frame[old.SIDE:],8*(len(frame)-old.SIDE)); used=0
    for j,(a,b) in enumerate(BANDS):
        bits,step=struct.unpack_from('<Be',frame,j*3)
        if bits==1 or bits>15 or not np.isfinite(step) or step<=0: raise ValueError('invalid raw side information')
        if bits:
            for k in range(a,b):
                q=r.get(bits)
                if q>=1<<(bits-1): q-=1<<bits
                c[k]=q*step
            used+=(b-a)*bits
    trailing=r.total-r.pos
    if trailing and r.value&((1<<trailing)-1): raise ValueError('nonzero raw padding')
    return c,dict(side_bits=old.SIDE*8,coefficient_bits=used,framing_bits=0,padding_bits=r.total-used)

def schedule(length,bps,compact):
    frames=(length+N-1)//N+1
    minimum=MIN_COMPACT if compact else old.SIDE
    size=max(HEADER.size+frames*minimum,round(length/FS*bps/8))
    sizes=np.diff(np.arange(frames+1,dtype=np.int64)*(size-HEADER.size)//frames)
    return size,sizes

def global_masking_curves(x,coeff,model='baseline',temporal=False):
    """Compute the final per-bin global masking threshold used by the encoder.

    Baseline combines ATH and all spectral masker contributions. Improved
    applies attack-gated temporal control *at each bin*, before band mapping.
    There is no post-hoc reconstruction of curves from band allowances.
    """
    raw=np.array([old.masking(frame,model)[0] for frame in coeff])
    floor=old.masking(np.zeros(N),model)[0]
    controlled=raw.copy(); attacks=[]; ratios=[]
    padded=np.pad(x,(N,len(coeff)*N-len(x)))
    # Fixed a priori, without fitting the supplied SQAM excerpts.
    for i in range(len(coeff)):
        block=padded[i*N:i*N+2*N].reshape(8,256)
        energy=np.mean(block*block,axis=1)
        rise=float(np.max(energy[1:]/np.maximum(energy[:-1],1e-10)))
        attack=rise>8 and float(energy.max())>1e-7
        attacks.append(bool(attack)); ratios.append(rise)
        if temporal and attack:
            prev=raw[i-1] if i else floor
            prev2=raw[i-2] if i>1 else floor
            controlled[i]=np.maximum(floor,np.minimum(raw[i],np.minimum(2*prev,16*prev2)))
    return controlled,dict(attack_frames=attacks,rise_ratios=ratios,
                           baseline_global_curves=raw)

def allowances(x,coeff,model,temporal):
    """Map the actual final global masking curves to linear band-power sums."""
    curves,diagnostic=global_masking_curves(x,coeff,model,temporal)
    raw=diagnostic.pop('baseline_global_curves')
    raw_bands=np.column_stack([raw[:,a:b].sum(axis=1) for a,b in BANDS])
    controlled=np.column_stack([curves[:,a:b].sum(axis=1) for a,b in BANDS])
    diagnostic.update(raw_allowances=raw_bands.tolist(),controlled_allowances=controlled.tolist(),
                      pam_revision='per-bin-temporal-v1')
    return controlled,diagnostic

def encode(x,path,kbps=96,packing='compact',temporal=True,model='baseline'):
    if packing not in ('raw','compact') or model not in ('baseline','tonal') or kbps not in (64,96,128):
        raise ValueError('unsupported encoder settings')
    x=np.asarray(x,dtype=np.float64); coeff=old.analyze(x)
    compact=packing=='compact'; size,sizes=schedule(len(x),kbps*1000,compact)
    allow,diagnostic=allowances(x,coeff,model,temporal)
    body=bytearray(); totals=dict(side_bits=0,coefficient_bits=0,framing_bits=0,padding_bits=0)
    for frame,threshold,nbytes in zip(coeff,allow,sizes):
        if compact:
            options,_=allocate_compact(frame,threshold,8*int(nbytes)-16)
            packed,stats=pack_compact(options,int(nbytes))
        else:
            options,used=old.allocate(frame,threshold,8*(int(nbytes)-old.SIDE))
            packed=old.pack_frame(options,int(nbytes))
            stats=dict(side_bits=old.SIDE*8,coefficient_bits=used,framing_bits=0,
                       padding_bits=8*(int(nbytes)-old.SIDE)-used)
        body.extend(packed)
        for k,v in stats.items(): totals[k]+=v
    flags=int(model=='tonal')|2*int(temporal)|4*int(compact)
    Path(path).write_bytes(HEADER.pack(b'EAC2',2,flags,N,FS,len(x),len(coeff),kbps*1000,zlib.crc32(body))+body)
    assert Path(path).stat().st_size==size
    return dict(header_bits=8*HEADER.size,**{k:int(v) for k,v in totals.items()}),diagnostic

def read_stream(path):
    data=Path(path).read_bytes()
    if len(data)<HEADER.size: raise ValueError('truncated header')
    magic,version,flags,n,fs,length,frames,bps,crc=HEADER.unpack_from(data)
    if (magic,version,n,fs)!=(b'EAC2',2,N,FS) or flags>7 or bps not in (64000,96000,128000):
        raise ValueError('unsupported EAC2 header')
    minimum=MIN_COMPACT if flags&4 else old.SIDE
    if frames!=(length+N-1)//N+1 or frames>(len(data)-HEADER.size)//minimum:
        raise ValueError('impossible frame dimensions')
    size,sizes=schedule(length,bps,bool(flags&4))
    if frames!=len(sizes) or len(data)!=size: raise ValueError('invalid dimensions or file size')
    body=data[HEADER.size:]
    if zlib.crc32(body)!=crc: raise ValueError('CRC mismatch')
    coeff=np.zeros((frames,N)); pos=0
    totals=dict(header_bits=8*HEADER.size,side_bits=0,coefficient_bits=0,framing_bits=0,padding_bits=0)
    for i,nbytes in enumerate(sizes):
        frame=body[pos:pos+nbytes]; pos+=int(nbytes)
        coeff[i],stats=(unpack_compact if flags&4 else unpack_raw)(frame)
        for k,v in stats.items(): totals[k]+=v
    if sum(totals.values())!=len(data)*8: raise AssertionError('accounting mismatch')
    return coeff,length,{k:int(v) for k,v in totals.items()}

def decode(path):
    if Path(path).read_bytes()[:4]==b'EAC1': return old.decode(path)
    coeff,length,_=read_stream(path)
    return old.synthesize(coeff,length)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('encode'); e.add_argument('input'); e.add_argument('output')
    e.add_argument('--kbps',type=int,choices=[64,96,128],default=96)
    e.add_argument('--packing',choices=['raw','compact'],default='compact')
    e.add_argument('--temporal',action=argparse.BooleanOptionalAction,default=True)
    e.add_argument('--model',choices=['baseline','tonal'],default='baseline')
    d=sub.add_parser('decode'); d.add_argument('input'); d.add_argument('output')
    a=p.parse_args()
    if a.command=='encode': encode(old.read_wav(a.input),a.output,a.kbps,a.packing,a.temporal,a.model)
    else: sf.write(a.output,decode(a.input),FS,subtype='FLOAT')

if __name__=='__main__': main()
