# Copyright (C) 2026 Weicong Zhang.
# Developer: Weicong Zhang <2012303830@qq.com>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lossless conversion between native Gaussian arrays and binary 3DGS PLY."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def degree_from_rest(count):
    degree = math.isqrt(count // 3 + 1) - 1
    if count % 3 or degree not in range(4) or 3 * ((degree + 1)**2 - 1) != count:
        raise ValueError('Invalid spherical-harmonic coefficient count')
    return degree


def read_map(path):
    """Return memory-mapped arrays in optimizer order, without activating parameters."""
    import numpy as np
    path = Path(path)
    if path.suffix == '.bin':
        with path.open('rb') as stream:
            header = stream.read(8)
        if len(header) != 8:
            raise ValueError('Truncated Gaussian map header')
        count, = struct.unpack('<q', header)
        size = path.stat().st_size - 8
        if count <= 0 or size % (count * 4):
            raise ValueError('Invalid Gaussian map size')
        rest = size // (count * 4) - 14
        degree = degree_from_rest(rest)
        arrays = []
        offset = 8
        for shape in [(count, 3), (count, 1, 3), (count, rest//3, 3), (count, 1), (count, 3), (count, 4)]:
            length = math.prod(shape)
            arrays.append(np.memmap(path, dtype='<f4', mode='r', offset=offset, shape=shape)
                          if length else np.empty(shape, dtype='<f4'))
            offset += length * 4
        return degree, arrays
    if path.suffix != '.ply':
        raise ValueError('Expected .bin or binary .ply Gaussian map')
    with path.open('rb') as stream:
        if stream.readline() != b'ply\n':
            raise ValueError('Invalid PLY magic')
        names, count, binary, elements = [], 0, False, 0
        while stream.tell() <= 65536:
            line = stream.readline()
            if not line:
                raise ValueError('Truncated PLY header')
            words = line.decode('ascii').strip().split()
            if words == ['end_header']:
                break
            if words[:1] == ['format']:
                binary = words == ['format', 'binary_little_endian', '1.0']
            elif words[:1] == ['element']:
                elements += 1
                if len(words) != 3 or words[1] != 'vertex':
                    raise ValueError('Only Gaussian vertex PLY is supported')
                count = int(words[2])
            elif words[:1] == ['property']:
                if len(words) != 3 or words[1] not in ('float', 'float32'):
                    raise ValueError('Gaussian PLY properties must be float32')
                names.append(words[2])
        else:
            raise ValueError('PLY header too large')
        offset = stream.tell()
    if not binary or elements != 1 or count <= 0 or len(set(names)) != len(names):
        raise ValueError('Invalid Gaussian PLY layout')
    if path.stat().st_size != offset + count * len(names) * 4:
        raise ValueError('Truncated or oversized Gaussian PLY')
    rest = len([name for name in names if name.startswith('f_rest_')])
    degree = degree_from_rest(rest)
    matrix = np.memmap(path, dtype='<f4', mode='r', offset=offset, shape=(count, len(names)))
    def columns(properties):
        try:
            indices = [names.index(name) for name in properties]
        except ValueError as error:
            raise ValueError('Missing Gaussian property: '+str(properties)) from error
        if not indices:
            return matrix[:, 0:0]
        if indices != list(range(indices[0], indices[0]+len(indices))):
            raise ValueError('Gaussian property groups must be contiguous and ordered')
        return matrix[:, indices[0]:indices[-1]+1]
    arrays = [columns(['x','y','z']), columns(['f_dc_'+str(i) for i in range(3)]).reshape(count,1,3),
              columns(['f_rest_'+str(i) for i in range(rest)]).reshape(count,3,rest//3).transpose(0,2,1),
              columns(['opacity']), columns(['scale_'+str(i) for i in range(3)]), columns(['rot_'+str(i) for i in range(4)])]
    return degree, arrays


def convert(source, destination, chunk_size=32768):
    import numpy as np
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError('Refusing to overwrite map: '+str(destination))
    if destination.suffix not in ('.ply', '.bin'):
        raise ValueError('Destination must end in .ply or .bin')
    degree, arrays = read_map(source)
    count = len(arrays[0])
    rest = 3 * ((degree + 1)**2 - 1)
    names = ['x','y','z','nx','ny','nz'] + ['f_dc_'+str(i) for i in range(3)] + ['f_rest_'+str(i) for i in range(rest)] + ['opacity'] + ['scale_'+str(i) for i in range(3)] + ['rot_'+str(i) for i in range(4)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+destination.stem+'-', suffix=destination.suffix, dir=destination.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, 'wb') as stream:
            if destination.suffix == '.ply':
                header = ['ply', 'format binary_little_endian 1.0', 'element vertex '+str(count)]
                header += ['property float '+name for name in names] + ['end_header']
                stream.write(('\n'.join(header)+'\n').encode('ascii'))
                for start in range(0, count, chunk_size):
                    end = min(count, start+chunk_size)
                    xyz, dc, sh, opacity, scale, rotation = [a[start:end] for a in arrays]
                    block = np.concatenate([xyz, np.zeros_like(xyz), dc.reshape(end-start,3),
                        sh.transpose(0,2,1).reshape(end-start,rest), opacity, scale, rotation], axis=1)
                    if not np.isfinite(block).all():
                        raise ValueError('Nonfinite Gaussian parameter')
                    block.astype('<f4', copy=False).tofile(stream)
            else:
                stream.write(struct.pack('<q',count))
                for array in arrays:
                    for start in range(0,count,chunk_size):
                        block = np.ascontiguousarray(array[start:start+chunk_size], dtype='<f4')
                        if not np.isfinite(block).all():
                            raise ValueError('Nonfinite Gaussian parameter')
                        block.tofile(stream)
        check_degree, check_arrays = read_map(temporary)
        if check_degree != degree:
            raise ValueError('Converted SH degree differs')
        for original, restored in zip(arrays,check_arrays):
            for start in range(0,count,chunk_size):
                if not np.array_equal(original[start:start+chunk_size],restored[start:start+chunk_size]):
                    raise ValueError('Gaussian conversion changed parameter values')
        del check_arrays
        # Atomic create-without-overwrite, including when another writer raced us.
        os.link(temporary,destination)
        return {'gaussians':count,'sh_degree':degree,'sha256':sha256(destination),
                'format':'binary_little_endian Gaussian PLY' if destination.suffix=='.ply' else 'native Gaussian BIN',
                'parameter_values_verified':True}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(convert(args.source,args.destination)))


if __name__=='__main__':
    main()
