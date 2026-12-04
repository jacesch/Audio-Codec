"""EAC1 educational perceptual codec. Not an MPEG/AAC bitstream."""
import argparse
import struct
import zlib
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import dct

FS, N = 48000, 1024
WIN = np.sin(np.pi * (np.arange(2*N)+.5)/(2*N))
FREQ = (np.arange(N)+.5)*FS/(2*N)
BARK = 13*np.arctan(.00076*FREQ)+3.5*np.arctan((FREQ/7500)**2)
EDGES = np.unique(np.r_[0, np.searchsorted(BARK, np.arange(1,25)), N])
BANDS = list(zip(EDGES[:-1], EDGES[1:]))
NB = len(BANDS)
HEADER = struct.Struct('<4sBBHIQIII')  # magic, version, model, N, fs, length, frames, bps, crc
SIDE = NB*3  # uint8 width and float16 step, per band

def analyze(x):
    """Sine-window MDCT, orthonormal DCT-IV fold; pad both boundaries."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('expected finite mono samples')
    frames = (len(x)+N-1)//N+1
    padded = np.pad(x, (N, frames*N-len(x)))
    v = np.lib.stride_tricks.sliding_window_view(padded, 2*N)[::N]*WIN
    folded = np.concatenate((-v[:,3*N//2-1:N-1:-1]-v[:,3*N//2:],
                              v[:,:N//2]-v[:,N-1:N//2-1:-1]), axis=1)
    return dct(folded, type=4, norm='ortho', axis=1)

def synthesize(coeff, length):
    f = dct(coeff, type=4, norm='ortho', axis=1)
    v = np.zeros((len(f),2*N))
    v[:,:N//2] = f[:,N//2:]
    v[:,N//2:N] = -f[:,N//2:][:,::-1]
    v[:,N:3*N//2] = -f[:,:N//2][:,::-1]
    v[:,3*N//2:] = -f[:,:N//2]
    y = np.zeros((len(f)+1)*N)
    for i in range(len(f)):
        y[i*N:i*N+2*N] += v[i]*WIN
    return y[N:N+length]

def masking(c, model='baseline'):
    """Return per-bin global allowance and per-band sums, in MDCT power units.

    Convention: 0 dBFS-bin power := N/2, a nominal sinusoidal power reference.
    Sine-window MDCT values are phase dependent; this is not a calibrated FFT SPL.
    Assumed playback calibration 96 dB SPL for 0 dBFS; not a calibrated ear model.
    Tonality is local spectral flatness mapped linearly from 0 to -60 dB.
    """
    p = c*c
    fk = np.maximum(FREQ/1000, .02)
    ath_db = 3.64*fk**(-.8)-6.5*np.exp(-.6*(fk-3.3)**2)+.001*fk**4
    ath = (N/2)*10**((np.clip(ath_db,-20,100)-96)/10)
    centers = np.array([BARK[a:b].mean() for a,b in BANDS])
    delta = BARK[:,None]-centers[None,:]
    spread = 10**(-np.where(delta>=0, 12*delta, -27*delta)/10)
    spread /= spread.sum(axis=0)
    energy, tone = [], []
    for a,b in BANDS:
        v = p[a:b]+1e-30
        flat_db = 10*np.log10(np.exp(np.mean(np.log(v)))/np.mean(v))
        tone.append(np.clip(-flat_db/60,0,1))
        energy.append(p[a:b].sum())
    tone = np.array(tone)
    # Single experimental change: 12 dB fixed offset -> 6..18 dB tonality offset.
    offset = np.full(NB,12.) if model=='baseline' else 6+12*tone
    curve = ath + spread @ (np.array(energy)*10**(-offset/10))
    allowance = np.array([curve[a:b].sum() for a,b in BANDS])
    return curve, allowance, tone

def candidates(c):
    """Quantize each band at 0 or 2..15 signed bits; measure real distortion."""
    out = []
    for a,b in BANDS:
        v = c[a:b]
        peak = np.max(np.abs(v), initial=0)
        opts = [(0, 1., np.zeros(b-a,dtype=np.int32), float(v@v), 0)]
        for bits in range(2,16):
            limit = 2**(bits-1)-1
            # Round scale upward on float16 grid so quantizer cannot overflow.
            step = np.float16(max(peak/limit, float(np.nextafter(np.float16(0),np.float16(1)))))
            if float(step)*limit < peak:
                step = np.nextafter(step,np.float16(np.inf))
            if not np.isfinite(step):
                raise ValueError('coefficient range exceeds EAC1 scale representation')
            q = np.clip(np.rint(v/float(step)),-limit,limit).astype(np.int32)
            err = v-q*float(step)
            opts.append((bits,float(step),q,float(err@err),(b-a)*bits))
        out.append(opts)
    return out

def allocate(c, allowance, budget):
    opts = candidates(c)
    costs = np.array([[o[4] for o in band] for band in opts])
    errors = np.array([[o[3] for o in band] for band in opts])/np.maximum(allowance[:,None],1e-30)
    rows = np.arange(NB)
    lo,hi = 0., max(float(np.max(errors)),1.)
    selected = np.zeros(NB,dtype=int)
    # Lagrangian search supplies a feasible starting allocation; greedy upgrades
    # use the residual budget. No unmeasured high-resolution noise assumption.
    for _ in range(48):
        mid = (lo+hi)/2
        trial = np.argmin(errors+mid*costs,axis=1)
        if costs[rows,trial].sum()>budget:
            lo = mid
        else:
            hi = mid
            selected = trial
    spent = int(costs[rows,selected].sum())
    # Greedy measured reduction in sum(error_band/allowance_band) per added bit.
    # Check all upgrades: small non-monotonic quantizer errors are permitted.
    while True:
        best = None
        for j,band in enumerate(opts):
            old = band[selected[j]]
            for k in range(selected[j]+1,len(band)):
                cost = band[k][4]-old[4]
                if spent+cost <= budget:
                    gain = (old[3]-band[k][3])/max(allowance[j],1e-30)/cost
                    if gain>0 and (best is None or gain>best[0]):
                        best = (gain,j,k,cost)
        if best is None:
            break
        _,j,k,cost = best
        selected[j] = k
        spent += cost
    return [o[k] for o,k in zip(opts,selected)], spent

def pack_frame(options, size):
    side = bytearray()
    payload = 0
    count = 0
    for bits,step,q,_,_ in options:
        side.extend(struct.pack('<Be',bits,step))
        if bits:
            for value in q:
                payload = (payload<<bits) | (int(value)&((1<<bits)-1))
                count += bits
    data = bytes(side)+((payload<<(8*((count+7)//8)-count)).to_bytes((count+7)//8,'big'))
    if len(data)>size:
        raise AssertionError('rate controller overflow')
    return data+bytes(size-len(data))

def file_size(length, bps):
    # Empty/short files have an unavoidable minimum header and side-information cost.
    frames = (length+N-1)//N+1
    return max(HEADER.size+frames*SIDE, round(length/FS*bps/8))

def frame_sizes(length,bps,frames):
    payload = file_size(length,bps)-HEADER.size
    return np.diff(np.arange(frames+1,dtype=np.int64)*payload//frames)

def encode(x, path, kbps=96, model='baseline'):
    if model not in ('baseline','tonal') or kbps not in (64,96,128):
        raise ValueError('model baseline|tonal; rate 64|96|128')
    c = analyze(x)
    sizes = frame_sizes(len(x),kbps*1000,len(c))
    body = bytearray()
    for frame,size in zip(c,sizes):
        _,allow,_ = masking(frame,model)
        options,_ = allocate(frame,allow,8*(int(size)-SIDE))
        body.extend(pack_frame(options,int(size)))
    header = HEADER.pack(b'EAC1',1,int(model=='tonal'),N,FS,len(x),len(c),kbps*1000,zlib.crc32(body))
    Path(path).write_bytes(header+body)

def decode(path):
    data = Path(path).read_bytes()
    if len(data)<HEADER.size:
        raise ValueError('truncated header')
    magic,version,model,n,fs,length,frames,bps,crc = HEADER.unpack_from(data)
    if (magic,version,n,fs)!=(b'EAC1',1,N,FS) or model>1 or bps not in (64000,96000,128000):
        raise ValueError('unsupported header')
    if frames!=(length+N-1)//N+1 or len(data)!=file_size(length,bps):
        raise ValueError('invalid dimensions or file size')
    body = data[HEADER.size:]
    if zlib.crc32(body)!=crc:
        raise ValueError('CRC mismatch')
    c = np.zeros((frames,N))
    pos = 0
    for i,size in enumerate(frame_sizes(length,bps,frames)):
        frame = body[pos:pos+size]
        pos += size
        info = [struct.unpack_from('<Be',frame,j*3) for j in range(NB)]
        if any(bits==1 or bits>15 or not np.isfinite(step) or step<=0 for bits,step in info):
            raise ValueError('invalid quantizer')
        used = sum((b-a)*bits for (a,b),(bits,_) in zip(BANDS,info))
        if used>8*(size-SIDE):
            raise ValueError('invalid frame payload')
        bitpos = 0
        payload = frame[SIDE:]
        value = int.from_bytes(payload,'big')
        total = 8*len(payload)
        for (a,b),(bits,step) in zip(BANDS,info):
            if bits:
                for k in range(a,b):
                    q = (value>>(total-bitpos-bits))&((1<<bits)-1)
                    if q>=1<<(bits-1):
                        q -= 1<<bits
                    c[i,k] = q*step
                    bitpos += bits
    return synthesize(c,length)

def read_wav(path):
    x,fs = sf.read(path,dtype='float64')
    if fs!=FS or x.ndim!=1:
        raise ValueError('input must be 48 kHz mono; use experiment.py prepare')
    return x

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    e = sub.add_parser('encode'); e.add_argument('input'); e.add_argument('output')
    e.add_argument('--kbps',type=int,default=96); e.add_argument('--model',choices=['baseline','tonal'],default='baseline')
    d = sub.add_parser('decode'); d.add_argument('input'); d.add_argument('output')
    args = p.parse_args()
    if args.command=='encode':
        encode(read_wav(args.input),args.output,args.kbps,args.model)
    else:
        # Float WAV avoids clipping or level changes from PCM16 output conversion.
        sf.write(args.output,decode(args.input),FS,subtype='FLOAT')

if __name__=='__main__':
    main()
