import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_freihand import download
from prepare_freihand_trial import convert, rank


class Response(io.BytesIO):
    def __init__(self, raw, status, headers):
        super().__init__(raw);self.status, self.headers = status, headers


class FreiHANDTests(unittest.TestCase):
    def test_projection_is_camera_projection_not_depth_as_visibility(self):
        points = np.zeros((21, 3));points[:, 0] = np.linspace(.2, .8, 21);points[:, 1] = np.linspace(.3, .7, 21)
        points[:, 2] = 1;points[8, 0] = 1.2
        result = convert(points, np.diag([224, 224, 1]), 224, 224)
        values = np.asarray([float(value) for value in result.split()])
        self.assertEqual(len(values), 68)
        joints = values[5:].reshape(21, 3)
        np.testing.assert_allclose(joints[0], [.2, .3, 2])
        self.assertEqual(joints[8, 2], 0)
        self.assertEqual(joints[8, 0], 1)
        self.assertTrue(set(joints[:, 2]) <= {0, 2})

    def test_invalid_projection_and_degenerate_boxes_are_rejected(self):
        points = np.ones((21, 3));camera = np.eye(3)
        self.assertIsNone(convert(points, camera, 224, 224))
        points[:, 2] = -1
        self.assertIsNone(convert(points, camera, 224, 224))
        points[0, 0] = float('nan')
        self.assertIsNone(convert(points, camera, 224, 224))

    def test_version_assignment_is_fixed_once_per_base_identity(self):
        first = {i: int(rank(f'version:{i}')[:8],16) % 4 for i in range(100)}
        second = {i: int(rank(f'version:{i}')[:8],16) % 4 for i in reversed(range(100))}
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {0, 1, 2, 3})
        self.assertEqual(len({i + version * 32560 for i, version in first.items()}), 100)

    def test_range_download_assembles_and_verifies_resume_and_detects_corruption(self):
        raw = b'official-test-payload'
        def request(req, timeout=None):
            if req.get_method() == 'HEAD':return Response(b'',200,{'Content-Length':str(len(raw)),'ETag':'fixed'})
            self.assertEqual(req.get_header('Range'),f'bytes=0-{len(raw)-1}')
            return Response(raw,206,{'Content-Range':f'bytes 0-{len(raw)-1}/{len(raw)}'})
        with TemporaryDirectory() as directory, patch('fetch_freihand.FILES',{'test.zip':len(raw)}), \
             patch('fetch_freihand.urllib.request.urlopen',side_effect=request), patch('builtins.print'):
            root=Path(directory);result=download(root,'test.zip',2)
            self.assertEqual((root/'test.zip').read_bytes(),raw)
            self.assertEqual(result['sha256'],hashlib.sha256(raw).hexdigest())
            self.assertEqual(download(root,'test.zip',2)['sha256'],result['sha256'])
            (root/'test.zip').write_bytes(b'changed')
            with self.assertRaises(ValueError):download(root,'test.zip',2)

    def test_ignored_range_cannot_silently_trigger_a_full_download(self):
        def request(req, timeout=None):
            return Response(b'',200,{'Content-Length':'8','ETag':'fixed'})
        with TemporaryDirectory() as directory, patch('fetch_freihand.FILES',{'test.zip':8}), \
             patch('fetch_freihand.urllib.request.urlopen',side_effect=request), patch('fetch_freihand.time.sleep'):
            with self.assertRaisesRegex(ValueError,'ignored range'):download(Path(directory),'test.zip',1)
            self.assertFalse((Path(directory)/'test.zip').exists())


if __name__ == '__main__':unittest.main()
