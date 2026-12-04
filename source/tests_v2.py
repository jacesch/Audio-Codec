"""Meaningful EAC2 bitstream, compatibility, attack and fresh-process tests."""
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
import numpy as np
import soundfile as sf
import codec as old
import codec_v2 as c

class V2Tests(unittest.TestCase):
    def test_lossless_coefficient_packing(self):
        rng=np.random.default_rng(310)
        modes=set()
        for pattern in ['zeros','sparse','uniform','negative']:
            options=[]; reference=np.zeros(c.N)
            for j,(a,b) in enumerate(c.BANDS):
                bits=2+j%14; limit=2**(bits-1)-1
                q=rng.integers(-limit,limit+1,b-a,dtype=np.int32)
                if pattern=='zeros': q[:]=0
                if pattern=='sparse': q[rng.random(b-a)<.9]=0
                if pattern=='negative': q[:]=-limit
                step=float(np.float16(.03125))
                options.append((bits,step,q,0.,0))
                reference[a:b]=q*step
                modes.add(c.entropy_choice(q,bits)[0])
            packed,stats=c.pack_compact(options,4096)
            coeff,parsed=c.unpack_compact(packed)
            np.testing.assert_array_equal(coeff,reference)
            self.assertEqual(stats,parsed)
            self.assertEqual(sum(stats.values()),4096*8)
        self.assertEqual(modes,{0,1})

    def test_raw_legacy_equivalence_and_backward_decoder(self):
        x=np.random.default_rng(1).normal(0,.03,8193)
        with tempfile.TemporaryDirectory() as t:
            a,b=Path(t)/'old.eac',Path(t)/'new.eac'
            old.encode(x,a,64,'baseline')
            c.encode(x,b,64,'raw',False)
            np.testing.assert_array_equal(old.decode(a),c.decode(b))
            np.testing.assert_array_equal(c.decode(a),old.decode(a))
            self.assertEqual(a.read_bytes()[32:],b.read_bytes()[32:])

    def test_all_settings_and_arbitrary_lengths(self):
        rng=np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'test.eac'
            for n in [0,1,1023,1024,1025,7101]:
                x=rng.normal(0,.02,n)
                for packing in ['raw','compact']:
                    for temporal in [False,True]:
                        for model in ['baseline','tonal']:
                            for rate in [64,96,128]:
                                stats,_=c.encode(x,path,rate,packing,temporal,model)
                                json.dumps(stats)  # logging/reporting must accept every bit counter
                                coeff,length,parsed=c.read_stream(path)
                                y=c.decode(path)
                                self.assertEqual(length,n); self.assertEqual(len(y),n)
                                self.assertTrue(np.isfinite(y).all())
                                self.assertEqual(stats,parsed)
                                self.assertEqual(sum(stats.values()),path.stat().st_size*8)
                                self.assertEqual(path.stat().st_size,c.schedule(n,rate*1000,packing=='compact')[0])

    def test_attack_control_is_bounded_and_active(self):
        x=np.zeros(12000)
        x[5000:6500]=.6*np.random.default_rng(7).normal(size=1500)
        coeff=old.analyze(x)
        raw,_=c.allowances(x,coeff,'baseline',False)
        controlled,info=c.allowances(x,coeff,'baseline',True)
        floor=old.masking(np.zeros(c.N))[1]
        self.assertTrue(any(info['attack_frames']))
        self.assertTrue(np.any(controlled<raw*.99))
        self.assertTrue(np.all(controlled<=raw*(1+1e-12)))
        self.assertTrue(np.all(controlled>=floor))
        for i,attack in enumerate(info['attack_frames']):
            if not attack: np.testing.assert_array_equal(controlled[i],raw[i])
        silence,_=c.allowances(np.zeros(12000),old.analyze(np.zeros(12000)),'baseline',True)
        self.assertTrue(np.isfinite(silence).all())

    def test_fresh_decoder_and_corrupt_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            for filename in ['codec.py','codec_v2.py']: shutil.copy(Path(__file__).parent/filename,p/filename)
            x=.2*np.sin(2*np.pi*900*np.arange(4800)/48000)
            path=p/'only_input.eac'; c.encode(x,path)
            subprocess.run([sys.executable,'codec_v2.py','decode','only_input.eac','output.wav'],cwd=p,check=True,capture_output=True)
            y,fs=sf.read(p/'output.wav')
            self.assertEqual(fs,48000); np.testing.assert_allclose(y,c.decode(path),atol=3e-8)
            good=path.read_bytes()
            for bad in [b'junk',good[:-1],good+b'\0',good[:40]+bytes([good[40]^1])+good[41:]]:
                path.write_bytes(bad)
                with self.assertRaises(ValueError): c.decode(path)
            # Malformed metadata with a correct CRC must also be rejected.
            bad=bytearray(good); bad[34]=(bad[34]&15)|16  # illegal first width=1
            struct.pack_into('<I',bad,28,zlib.crc32(bad[32:])); path.write_bytes(bad)
            with self.assertRaises(ValueError): c.decode(path)
            # Impossible dimensions must fail before a large allocation.
            fields=list(c.HEADER.unpack(good[:32])); fields[5]=2**50; fields[6]=2**32-1
            path.write_bytes(c.HEADER.pack(*fields)+good[32:])
            with self.assertRaises(ValueError): c.decode(path)

    def test_global_curves_are_integrated_before_allocation(self):
        rng=np.random.default_rng(61)
        x=.002*rng.normal(size=16000)
        x[5000:7500]+=.4*rng.normal(size=2500)
        coeff=old.analyze(x)
        baseline,_=c.global_masking_curves(x,coeff,'baseline',False)
        improved,info=c.global_masking_curves(x,coeff,'baseline',True)
        allowances,_=c.allowances(x,coeff,'baseline',True)
        ath=old.masking(np.zeros(c.N))[0]
        self.assertEqual(improved.shape,coeff.shape)
        self.assertTrue(np.all(improved>=ath))
        self.assertTrue(np.all(improved<=baseline))
        self.assertTrue(np.any(improved<baseline*.99))
        expected=np.column_stack([improved[:,a:b].sum(axis=1) for a,b in c.BANDS])
        np.testing.assert_array_equal(allowances,expected)
        for i,attack in enumerate(info['attack_frames']):
            if not attack: np.testing.assert_array_equal(improved[i],baseline[i])
        # This regression distinguishes per-bin control from the former method
        # of capping a band sum and manufacturing a per-bin display afterward.
        raw_bands=np.column_stack([baseline[:,a:b].sum(axis=1) for a,b in c.BANDS])
        floor_bands=np.array([ath[a:b].sum() for a,b in c.BANDS])
        former=raw_bands.copy()
        for i,attack in enumerate(info['attack_frames']):
            if attack:
                prev=raw_bands[i-1] if i else floor_bands
                prev2=raw_bands[i-2] if i>1 else floor_bands
                former[i]=np.maximum(floor_bands,np.minimum(raw_bands[i],np.minimum(2*prev,16*prev2)))
        self.assertTrue(np.any(allowances<former*(1-1e-8)))

    def test_entropy_reinvests_a_real_budget(self):
        frame=np.zeros(c.N); frame[30:50]=np.linspace(-1,1,20)
        allow=old.masking(frame)[1]
        opts,spent=c.allocate_compact(frame,allow,1000)
        packed,stats=c.pack_compact(opts,127)
        self.assertLessEqual(spent,1000)
        self.assertEqual(spent,stats['side_bits']+stats['coefficient_bits'])
        self.assertLess(stats['side_bits'],old.SIDE*8)
        np.testing.assert_allclose(c.unpack_compact(packed)[0],np.concatenate([o[2]*o[1] for o in opts]))

if __name__=='__main__':
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V2Tests))
    print(stream.getvalue())
    Path('output/results').mkdir(exist_ok=True)
    Path('output/results/tests_v2.txt').write_text(stream.getvalue())
    if not result.wasSuccessful(): sys.exit(1)
