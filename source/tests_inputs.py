"""Tests for input preparation without downloading any evaluation material."""
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import prepare_inputs as p

class PreparationTests(unittest.TestCase):
    def test_channel_average_first_ten_seconds_without_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'stereo.wav'
            x=np.empty((480005,2)); x[:,0]=.5; x[:,1]=0
            x[-5:]=.9
            sf.write(path,x,48000,subtype='DOUBLE')
            prepared,fs,channels=p.prepare_samples(path)
            self.assertEqual((fs,channels,len(prepared)),(48000,2,480000))
            np.testing.assert_array_equal(prepared,np.full(480000,.25))

    def test_short_recording_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'short.wav'; sf.write(path,np.zeros(20),44100)
            with self.assertRaises(ValueError): p.prepare_samples(path)

    def test_corrupt_download_rejected_and_partial_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'source.wav'
            with patch('urllib.request.urlopen',return_value=io.BytesIO(b'incorrect content')):
                with self.assertRaises(ValueError): p.fetch('https://example.com/file.wav',path,'0'*64)
            self.assertFalse(path.exists()); self.assertFalse(path.with_suffix('.wav.part').exists())

    def test_verified_download_and_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'source.wav'; data=b'fixture bytes'; digest=hashlib.sha256(data).hexdigest()
            with patch('urllib.request.urlopen',return_value=io.BytesIO(data)) as call:
                p.fetch('https://example.com/file.wav',path,digest)
                p.fetch('https://example.com/file.wav',path,digest)
                self.assertEqual(call.call_count,1)
            self.assertEqual(path.read_bytes(),data)

if __name__=='__main__': unittest.main(verbosity=2)
