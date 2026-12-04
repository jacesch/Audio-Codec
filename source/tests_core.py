"""Run with python tests.py. No original source recordings needed."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import codec as c

class CodecTests(unittest.TestCase):
    def test_perfect_reconstruction(self):
        rng = np.random.default_rng(937)
        records = []
        for n in [0,1,2,17,1023,1024,1025,2047,2048,2049,48001,480000]:
            cases = [rng.normal(0,.1,n),np.zeros(n),np.full(n,.2)]
            for edge in [0,n-1]:
                v = np.zeros(n)
                if n: v[edge]=.9
                cases.append(v)
            if n: cases.append(.5*np.sin(2*np.pi*1000*np.arange(n)/c.FS))
            for x in cases:
                y = c.synthesize(c.analyze(x),n)
                err = float(np.max(np.abs(x-y),initial=0))
                self.assertEqual(len(y),n)
                self.assertLess(err,2e-12)
                records.append({'length':n,'max_abs_error':err})
        Path('output/results').mkdir(exist_ok=True)
        Path('output/results/reconstruction_tests.json').write_text(json.dumps(records,indent=2))

    def test_pb_and_direct_kernel(self):
        np.testing.assert_allclose(c.WIN[:c.N]**2+c.WIN[c.N:]**2,1,atol=1e-14)
        x = np.random.default_rng(2).normal(size=2048)
        n = np.arange(2048); k=np.arange(1024)
        kernel = np.sqrt(2/1024)*np.cos(np.pi/1024*(n[:,None]+.5+512)*(k[None,:]+.5))
        padded = np.pad(x,(1024,1024))
        reference = (padded[:2048]*c.WIN)@kernel
        np.testing.assert_allclose(c.analyze(x)[0],reference,atol=2e-12)

    def test_binary_and_fresh_decoder(self):
        x = .3*np.sin(2*np.pi*997*np.arange(4800)/c.FS)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            shutil.copy(Path(c.__file__),root/'codec.py')
            for model in ['baseline','tonal']:
                for rate in [64,96,128]:
                    path=root/'only_input.eac'
                    c.encode(x,path,rate,model)
                    self.assertEqual(path.stat().st_size,c.file_size(len(x),rate*1000))
                    subprocess.run([sys.executable,'codec.py','decode','only_input.eac','output.wav'],cwd=root,check=True,capture_output=True)
                    y,fs=sf.read(root/'output.wav')
                    self.assertEqual(fs,c.FS); self.assertEqual(len(y),len(x))
                    np.testing.assert_allclose(y,c.decode(path),atol=3e-8)
                    good=path.read_bytes()
                    for bad in [good[:-1],good+b'\0',good[:40]+bytes([good[40]^1])+good[41:],b'junk']:
                        path.write_bytes(bad)
                        with self.assertRaises(ValueError): c.decode(path)
                    path.write_bytes(good)

    def test_empty_silent_and_arbitrary_codec_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            for n in [0,1,1023,1024,1025,4107]:
                path=Path(temp)/'test.eac'
                c.encode(np.zeros(n),path)
                y=c.decode(path)
                self.assertEqual(len(y),n)
                self.assertTrue(np.all(y==0))

    def test_model_and_allocator(self):
        rng=np.random.default_rng(1)
        for coeff in [np.zeros(c.N),rng.normal(size=c.N),np.eye(1,c.N,100)[0]]:
            for model in ['baseline','tonal']:
                curve,allow,tone=c.masking(coeff,model)
                self.assertTrue(np.all(curve>0))
                np.testing.assert_allclose(allow,[curve[a:b].sum() for a,b in c.BANDS])
                for budget in [0,500,2000]:
                    options,used=c.allocate(coeff,allow,budget)
                    self.assertLessEqual(used,budget)
                    self.assertEqual(used,sum(o[4] for o in options))

if __name__=='__main__': unittest.main(verbosity=2)
