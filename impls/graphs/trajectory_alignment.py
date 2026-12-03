"""CPU native acceleration of the same exact alignment used by the naive audit."""
import ctypes
import os
from pathlib import Path
import subprocess
import numpy as np
from impls.runtime.artifacts import sha
from impls.runtime.groups import locked

_FUNCTION=None


def bounded_frechet(a,b,grid,bound=4.):
    global _FUNCTION
    if _FUNCTION is None:
        source=Path(__file__).with_suffix('.cpp')
        cache=Path(os.environ['OGPC_TRAJECTORY_CACHE']);cache.mkdir(parents=True,exist_ok=True)
        library=cache/(sha(source)+'.so')
        with locked(cache/'compile.lock'):
            if not library.exists():
                temporary=library.with_suffix('.tmp.so')
                subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(temporary)],check=True)
                temporary.replace(library)
        fn=ctypes.CDLL(str(library)).trajectory_frechet
        pointer=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        matrix=np.ctypeslib.ndpointer(dtype=np.int32,ndim=2,flags='C_CONTIGUOUS')
        fn.argtypes=[pointer,ctypes.c_int,pointer,ctypes.c_int,matrix,ctypes.c_int,ctypes.c_int,*([ctypes.c_double]*4)]
        fn.restype=ctypes.c_double;_FUNCTION=fn
    a,b=np.ascontiguousarray(a,dtype=np.float64),np.ascontiguousarray(b,dtype=np.float64)
    return _FUNCTION(a,len(a),b,len(b),np.ascontiguousarray(grid.cells,dtype=np.int32),
        *grid.cells.shape,grid.unit,*grid.offset,bound)
