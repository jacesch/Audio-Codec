"""Standalone educational codec. Public PAM labels: baseline and improved."""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'output/.cache/matplotlib'))
import numpy as np
import soundfile as sf
import codec as core
import codec_v2 as codec
from metrics import measure,onsets,attack_metrics

MODELS={'baseline':False,'improved':True}
SOURCES=['speech','harpsichord','castanets']

def stem(source,model,rate,actual=None):
    actual=rate if actual is None else actual
    return f'{source}_{model}_target{rate}_actual{actual:.3f}kbps'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def measurements(): return list(csv.DictReader((ROOT/'output/results/measurements.csv').open(newline='')))

def write_environment():
    import scipy
    env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,soundfile=sf.__version__,
             models={'baseline':'compact coding; spectral masking only','improved':'same coding and spectral masking; pre-echo control enabled'},
             pam_revision='per-bin-temporal-v1',conditions=18,prior_material='Previously examined excerpts; no new unseen holdout.',
             source_sha256={p.name:sha(p) for p in (ROOT/'source').glob('*.py')})
    (ROOT/'output/results/environment.json').write_text(json.dumps(env,indent=2))

def refresh_manifest():
    files=[p for folder in ['data','output/encoded','output/decoded'] for p in (ROOT/folder).rglob('*') if p.is_file()]
    files.extend(ROOT/'output/results'/name for name in ['measurements.csv','source_provenance.json','environment.json','masking_frame.json'])
    files.extend((ROOT/'source').glob('*.py'))
    (ROOT/'output/results/sha256.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2))

def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    folder=ROOT/'output/results/figures'; folder.mkdir(exist_ok=True)
    x=core.read_wav(ROOT/'data/references/castanets_48k_mono_10s.wav')
    coeff=core.analyze(x)
    baseline_curves,_=codec.global_masking_curves(x,coeff,'baseline',False)
    improved_curves,diag=codec.global_masking_curves(x,coeff,'baseline',True)
    raw=np.column_stack([baseline_curves[:,a:b].sum(axis=1) for a,b in core.BANDS])
    controlled=np.column_stack([improved_curves[:,a:b].sum(axis=1) for a,b in core.BANDS])
    score=np.sum(10*np.log10(raw/controlled),axis=1)
    energy=np.sum(coeff*coeff,axis=1)
    valid=(energy>energy.max()*.01)&(np.arange(len(energy))>1)&(np.arange(len(energy))<len(energy)-2)
    i=int(np.argmax(np.where(valid,score,-np.inf)))
    curve=baseline_curves[i]; allow=raw[i]
    ath=core.masking(np.zeros(core.N),'baseline')[0]
    improved_curve=improved_curves[i]
    # Plot the encoder's actual PAM output directly, without band rescaling.
    encoder_allow,_=codec.allowances(x,coeff,'baseline',True)
    np.testing.assert_array_equal(controlled,encoder_allow)
    assert np.all(improved_curve>=ath)
    _,sizes=codec.schedule(len(x),96000,True); budget=8*int(sizes[i])-16
    baseline,_=codec.allocate_compact(coeff[i],allow,budget)
    improved,_=codec.allocate_compact(coeff[i],controlled[i],budget)
    for label,options in [('baseline',baseline),('improved',improved)]:
        stored,_,_=codec.read_stream(ROOT/f'output/encoded/{stem("castanets",label,96)}.eac')
        reconstructed=np.concatenate([o[2]*o[1] for o in options])
        np.testing.assert_array_equal(reconstructed,stored[i])
    db=lambda p:10*np.log10(np.maximum(p/(core.N/2),1e-16))
    fig,axes=plt.subplots(2,1,figsize=(9.4,6.4),layout='constrained')
    axes[0].semilogx(core.FREQ,db(coeff[i]**2),color='#6d8fb3',lw=.8,alpha=.7,label='Input MDCT power')
    axes[0].semilogx(core.FREQ,db(curve),lw=1.7,color='#165b8f',label='Baseline global masking curve')
    axes[0].semilogx(core.FREQ,db(improved_curve),lw=1.5,color='#d15a27',label='Improved global masking curve')
    axes[0].semilogx(core.FREQ,db(ath),lw=1.1,ls=':',color='#666666',label='Threshold in quiet (ATH)')
    axes[0].set(xlim=(20,24000),ylim=(-145,8),ylabel='dBFS-bin power',xlabel='Frequency (Hz)',
                title=f'Castanets frame {i}; center {i*1024/48000:.6f} s; window 42.667 ms')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    centers=[core.FREQ[a:b].mean() for a,b in core.BANDS]
    axes[1].step(centers,[o[0] for o in baseline],where='mid',color='#165b8f',label='Baseline')
    axes[1].step(centers,[o[0] for o in improved],where='mid',color='#d15a27',ls='--',label='Improved')
    axes[1].set(xscale='log',xlim=(20,24000),xlabel='Band center frequency (Hz)',ylabel='Signed coefficient width (bits)',
                title='Actual allocation at the same 96 kb/s frame budget')
    axes[1].grid(alpha=.2); axes[1].legend(fontsize=8)
    fig.savefig(folder/'global_masking_curve.png',dpi=180); plt.close(fig)
    info=dict(source='castanets',frame=i,center_seconds=i*1024/48000,
              window_start_seconds=(i-1)*1024/48000,window_end_seconds=(i+1)*1024/48000,
              rate_kbps=96,normalization='0 dBFS-bin = coefficient power N/2; assumed 96 dB SPL reference',
              pam_revision='per-bin-temporal-v1',
              method='Both curves are direct global_masking_curves outputs used by the encoder before band integration; no display-only rescaling.',
              changed_width_bands=int(sum(b[0]!=t[0] for b,t in zip(baseline,improved))),
              frequencies_hz=core.FREQ.tolist(),input_power=(coeff[i]**2).tolist(),baseline_curve=curve.tolist(),improved_curve=improved_curve.tolist(),hearing_threshold=ath.tolist(),
              bands=[dict(index=j,baseline_allowance=float(allow[j]),improved_allowance=float(controlled[i,j]),
                          baseline_width=int(baseline[j][0]),improved_width=int(improved[j][0]),
                          baseline_error=float(baseline[j][3]),improved_error=float(improved[j][3])) for j in range(core.NB)])
    (ROOT/'output/results/masking_frame.json').write_text(json.dumps(info,indent=2))
    positions=onsets(x); p=positions[len(positions)//2]
    a=max(0,p-2400); b=min(len(x),p+4800); time=np.arange(a,b)/48000
    fig,axes=plt.subplots(2,1,figsize=(9.4,6),layout='constrained')
    axes[0].plot(time,x[a:b],lw=.8,color='black',label='Reference')
    for label,color in [('baseline','#165b8f'),('improved','#d15a27')]:
        y=core.read_wav(ROOT/f'output/decoded/{stem("castanets",label,96)}.wav')
        axes[0].plot(time,y[a:b],lw=.7,alpha=.7,label=label.capitalize(),color=color)
        power=np.convolve((x[a:b]-y[a:b])**2,np.ones(48)/48,'same')
        axes[1].plot(time,10*np.log10(np.maximum(power,1e-15)),label=label.capitalize(),color=color,lw=.9)
    for ax in axes: ax.axvline(p/48000,color='gray',ls='--'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    axes[0].set(ylabel='Amplitude',title='Castanets, 96 kb/s: reference and reconstructed waveforms')
    axes[1].set(xlabel='Time (seconds)',ylabel='Error power (dBFS)',title='1 ms smoothed error; dashed line is an estimated onset')
    fig.savefig(folder/'attack_comparison.png',dpi=180); plt.close(fig)
    print(f'Figures saved; identified masking frame {i}, {info["changed_width_bands"]} changed band widths')

def verify():
    manifest=json.loads((ROOT/'output/results/sha256.json').read_text())
    for rel,digest in manifest.items(): assert sha(ROOT/rel)==digest,rel
    rows=measurements()
    assert len(rows)==18
    expected={(s,m,r) for s in SOURCES for m in MODELS for r in [64,96,128]}
    assert {(r['source'],r['model'],int(r['target_kbps'])) for r in rows}==expected
    for r in rows:
        name=stem(r['source'],r['model'],int(r['target_kbps']),float(r['actual_kbps']))
        path=ROOT/f'output/encoded/{name}.eac'; wav=ROOT/f'output/decoded/{name}.wav'
        _,length,stats=codec.read_stream(path)
        assert length==480000
        flags=codec.HEADER.unpack_from(path.read_bytes())[2]
        assert flags==(6 if r['model']=='improved' else 4)
        assert path.stat().st_size==int(r['bytes'])==int(r['target_kbps'])*1250
        assert float(r['actual_kbps'])==path.stat().st_size*8/10/1000==int(r['target_kbps'])
        assert sum(stats.values())==path.stat().st_size*8
        for k,v in stats.items(): assert int(r[k])==v
        y,fs=sf.read(wav)
        assert fs==48000 and y.ndim==1 and len(y)==480000
        np.testing.assert_allclose(y,codec.decode(path),atol=5e-8,rtol=1e-6)
    source_manifest=json.loads((ROOT/'output/results/source_provenance.json').read_text())
    for entry in source_manifest:
        assert sha(ROOT/f'data/references/{entry["source"]}_48k_mono_10s.wav')==entry['prepared_sha256']
    frame=json.loads((ROOT/'output/results/masking_frame.json').read_text())
    reference=core.read_wav(ROOT/f'data/references/{frame["source"]}_48k_mono_10s.wav')
    coeff=core.analyze(reference); i=frame['frame']
    for model,key in [('baseline','baseline_curve'),('improved','improved_curve')]:
        curves,_=codec.global_masking_curves(reference,coeff,'baseline',MODELS[model])
        np.testing.assert_array_equal(np.asarray(frame[key]),curves[i])
        bands=np.array([curves[i,a:b].sum() for a,b in core.BANDS])
        np.testing.assert_array_equal(bands,[b[f'{model}_allowance'] for b in frame['bands']])
    summary=dict(status='PASS',conditions=18,encoded_files=18,decoded_wavs=18,reference_wavs=3,
                 checked_hashes=len(manifest),rates_kbps=[64,96,128],labels=['baseline','improved'],
                 pam_revision='per-bin-temporal-v1',plotted_curves_are_direct_pam_outputs=True,
                 listening='No human listening is performed or inferred by this program.')
    (ROOT/'output/results/submission_audit.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

def reproduce(source_dir=None):
    from prepare_inputs import prepare
    prepare(source_dir)
    rows=[]
    for source in SOURCES:
        x=core.read_wav(ROOT/f'data/references/{source}_48k_mono_10s.wav'); positions=onsets(x)
        for rate in [64,96,128]:
            for model,temporal in MODELS.items():
                name=stem(source,model,rate); path=ROOT/f'output/encoded/{name}.eac'; wav=ROOT/f'output/decoded/{name}.wav'
                print('Encoding',name,flush=True)
                stats,_=codec.encode(x,path,rate,'compact',temporal,'baseline')
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'decode',str(path),str(wav)],check=True)
                y=core.read_wav(wav)
                rows.append(dict(source=source,model=model,packing='compact',temporal=temporal,target_kbps=rate,
                                 actual_kbps=path.stat().st_size*8/10/1000,bytes=path.stat().st_size,compression_ratio=768/rate,
                                 **measure(x,y),**attack_metrics(x,y,positions),**stats))
                with (ROOT/'output/results/measurements.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    figures(); write_environment()
    refresh_manifest(); verify()

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    for command in ['verify','figures','tests','manifest']: sub.add_parser(command)
    for command in ['prepare','reproduce']:
        operation=sub.add_parser(command)
        operation.add_argument('--source-dir',type=Path,help='folder containing the three original SQAM WAVs; otherwise download missing sources')
    e=sub.add_parser('encode'); e.add_argument('input'); e.add_argument('output'); e.add_argument('--model',choices=list(MODELS),required=True)
    e.add_argument('--kbps',type=int,choices=[64,96,128],default=96)
    d=sub.add_parser('decode'); d.add_argument('input'); d.add_argument('output')
    args=p.parse_args()
    if getattr(args,'source_dir',None) is not None: args.source_dir=args.source_dir.resolve()
    os.chdir(ROOT)
    (ROOT/'output/results').mkdir(parents=True,exist_ok=True)
    if args.command=='encode': codec.encode(core.read_wav(args.input),args.output,args.kbps,'compact',MODELS[args.model],'baseline')
    elif args.command=='decode': sf.write(args.output,codec.decode(args.input),48000,subtype='FLOAT')
    elif args.command=='verify': verify()
    elif args.command=='reproduce': reproduce(args.source_dir)
    elif args.command=='prepare':
        from prepare_inputs import prepare
        prepare(args.source_dir)
    elif args.command=='figures': figures()
    elif args.command=='manifest': write_environment(); refresh_manifest()
    elif args.command=='tests':
        for filename in ['tests_core.py','tests_v2.py','tests_inputs.py']:
            subprocess.run([sys.executable,str(ROOT/'source'/filename)],cwd=ROOT,check=True)

if __name__=='__main__': main()
