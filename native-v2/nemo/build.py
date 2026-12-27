"""Build in an x64 VS developer prompt with NVCC 12.9 and CUDA_PATH set."""
from pathlib import Path
import os, sys, subprocess, tempfile
from formats import generate
d=Path(__file__).resolve().parent
eng=(d.parent/'engine').resolve()
dest=d.parents[1]/'bin/nemo-native-v2'
dest.mkdir(exist_ok=True,parents=True)
flags=['nvcc','-std=c++17','-O3','-DWIZZA_NEMO_LATENT_MOE','--use_fast_math','-I'+str(eng/'include'),'-Xcompiler=/MT,/EHsc,/utf-8']
for sm in [75,80,86,89,120]:
    flags.append(f'-gencode=arch=compute_{sm},code=sm_{sm}')
flags.append('-gencode=arch=compute_75,code=compute_75')
probe='--test' in sys.argv
if probe: flags.append('-DWIZZA_NEMO_TEST')
with tempfile.TemporaryDirectory(dir=dest) as td:
    temp=Path(td)
    # Keep generated headers and intermediate objects out of the source tree.
    generate(eng,temp/'formats.cuh')
    name='probe.dll' if probe else 'nemo.dll'
    subprocess.run(flags+['-I'+td,'--shared',str(d/'nemo.cu'),str(eng/'src/kernels/cuda/native_moe.cu'),'-o',name],cwd=td,check=True)
    os.replace(temp/name,dest/name)
