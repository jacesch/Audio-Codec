"""Fetch the assignment's original SQAM files and reproduce their prepared inputs."""
import hashlib
import json
import math
import shutil
import urllib.request
import warnings
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
    'speech':{
        'filename':'49_female_speech_english_mono.wav',
        'original_sha256':'6f338a58fb447bd2a84dbdee13c788724f6e3c609cc97bd4502b667b7b35417e',
        'reference_samples_sha256':'bce17b78913fe9908030aec604ab830f464b4dcdbd51a726d06949c04809f9aa'},
    'harpsichord':{
        'filename':'40_harpsichord_arpegio_melodious_phrase_stereo.wav',
        'original_sha256':'23089ea8031f5166fa87c044f9ceb94215ee8edc755f69fe5feaea3f91e151ca',
        'reference_samples_sha256':'02aaa83a3e51875b715688e284a05da0e7bdd7cd42ffa24c2cb4a8a673b48460'},
    'castanets':{
        'filename':'27_castanets_single_tone_rhythm_stereo.wav',
        'original_sha256':'198527b5a137b2b2ee37837cee6c4cc959ce142408fb5c55bf22984eab8921bb',
        'reference_samples_sha256':'765e2b3f439b28ca097eb24ffc4fcbc5a3e6749d64ef9bbcef09fc248cc6c26c'}
}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def sample_sha(x):
    """Hash numerical samples, excluding WAV metadata such as creation time."""
    return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def prepare_samples(path):
    x,fs=sf.read(path,dtype='float64',always_2d=True)
    if len(x)<10*fs: raise ValueError('Original recording must contain at least 10 seconds')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite audio samples')
    channels=x.shape[1]
    x=x[:10*fs].mean(axis=1)
    g=math.gcd(fs,48000)
    if fs!=48000: x=resample_poly(x,48000//g,fs//g)[:480000]
    if len(x)!=480000: raise ValueError('Prepared excerpt must contain 480000 samples')
    return x,fs,channels

def fetch(url,destination,expected_sha):
    destination=Path(destination)
    if destination.exists():
        if sha(destination)!=expected_sha: raise ValueError(f'Original WAV checksum mismatch: {destination}')
        return
    partial=destination.with_suffix('.wav.part')
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'EducationalAudioCodec/1.0'})
        with urllib.request.urlopen(request,timeout=30) as response,partial.open('wb') as output:
            shutil.copyfileobj(response,output)
        if sha(partial)!=expected_sha: raise ValueError(f'Download checksum mismatch: {url}')
        partial.replace(destination)
    finally:
        if partial.exists(): partial.unlink()

def prepare(source_dir=None):
    for directory in ['data/originals','data/references','output/encoded','output/decoded','output/results/figures']:
        (ROOT/directory).mkdir(parents=True,exist_ok=True)
    source_dir=Path(source_dir).resolve() if source_dir is not None else None
    manifest=[]
    for name,settings in SOURCES.items():
        url='https://qoaformat.org/samples/sqam/'+settings['filename']
        original=ROOT/f'data/originals/{name}_original.wav'
        if source_dir is not None:
            choices=[source_dir/f'{name}_original.wav',source_dir/settings['filename']]
            provided=next((p for p in choices if p.is_file()),None)
            if provided is None: raise FileNotFoundError(f'Missing original SQAM WAV for {name} in {source_dir}')
            if sha(provided)!=settings['original_sha256']: raise ValueError(f'Original WAV checksum mismatch: {provided}')
            if provided!=original: shutil.copyfile(provided,original)
        else:
            print('Checking/downloading',name,flush=True)
            fetch(url,original,settings['original_sha256'])
        x,fs,channels=prepare_samples(original)
        prepared=ROOT/f'data/references/{name}_48k_mono_10s.wav'
        sf.write(prepared,x,48000,subtype='DOUBLE')
        actual_samples_sha=sample_sha(x)
        matching=actual_samples_sha==settings['reference_samples_sha256']
        if not matching:
            warnings.warn(f'{name}: prepared sample hash differs from the reference run; numerical library/platform differences may be responsible')
        manifest.append(dict(source=name,url=url,original_sha256=sha(original),original_fs=fs,original_channels=channels,
                             prepared_sha256=sha(prepared),prepared_samples_sha256=actual_samples_sha,
                             matches_reference_samples=matching,samples=len(x),prepared_peak=float(np.max(np.abs(x)))))
        print('Prepared',name,'48000 Hz mono, 480000 samples; reference sample match:',matching,flush=True)
    (ROOT/'output/results/source_provenance.json').write_text(json.dumps(manifest,indent=2))
    return manifest
