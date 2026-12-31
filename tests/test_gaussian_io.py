# SPDX-License-Identifier: GPL-3.0-or-later

"""Check full Gaussian parameters and external PLY property order."""
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from gold_slam.gaussian_io import convert, read_map


class GaussianIOTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def native(self,degree):
        count=3
        shapes=[(count,3),(count,1,3),(count,(degree+1)**2-1,3),(count,1),(count,3),(count,4)]
        arrays=[(np.arange(np.prod(s),dtype='<f4').reshape(s)+i*100)/16-3 for i,s in enumerate(shapes)]
        path=self.root/'source.bin'
        path.write_bytes(struct.pack('<q',count)+b''.join(a.tobytes() for a in arrays))
        return path,arrays

    def test_sh_order_and_exact_roundtrip(self):
        source,arrays=self.native(3)
        ply=self.root/'map.ply'
        convert(source,ply,chunk_size=2)
        # Parse the vertex table independently of read_map, including standard normal fields.
        header,body=ply.read_bytes().split(b'end_header\n',1)
        names=[line.split()[-1].decode() for line in header.splitlines() if line.startswith(b'property ')]
        vertices=np.frombuffer(body,dtype='<f4').reshape(3,len(names))
        np.testing.assert_array_equal(vertices[:,names.index('nx'):names.index('nz')+1],0)
        sh=arrays[2]
        for channel in range(3):
            for coefficient in range(15):
                np.testing.assert_array_equal(vertices[:,names.index('f_rest_'+str(channel*15+coefficient))],sh[:,coefficient,channel])
        for label,values in [('opacity',arrays[3][:,0]),('scale_0',arrays[4][:,0]),('rot_0',arrays[5][:,0])]:
            np.testing.assert_array_equal(vertices[:,names.index(label)],values)
        restored=self.root/'restored.bin'
        convert(ply,restored,chunk_size=2)
        self.assertEqual(source.read_bytes(),restored.read_bytes())

    def test_degree_zero(self):
        source,arrays=self.native(0)
        ply=self.root/'map.ply'
        convert(source,ply,chunk_size=1)
        degree,restored=read_map(ply)
        self.assertEqual(degree,0)
        for a,b in zip(arrays,restored):np.testing.assert_array_equal(a,b)

    def test_truncated_or_nonfinite_maps_are_not_published(self):
        source,arrays=self.native(3)
        destination=self.root/'map.ply'
        source.write_bytes(source.read_bytes()[:-1])
        with self.assertRaises(ValueError):convert(source,destination)
        self.assertFalse(destination.exists())
        source,arrays=self.native(3)
        with source.open('r+b') as stream:
            stream.seek(8);stream.write(struct.pack('<f',float('nan')))
        with self.assertRaisesRegex(ValueError,'Nonfinite'):convert(source,destination)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob('.map-*')))

    def test_existing_map_is_never_overwritten(self):
        source,_=self.native(1)
        destination=self.root/'map.ply'
        destination.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):convert(source,destination)
        self.assertEqual(destination.read_bytes(),b'existing')


if __name__=='__main__':unittest.main()
