"""Group-local convection plus configurable viscosity and fused RK output."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

import torch

from .grouped_convection import GroupedConvection
from .grouped_ldg import GroupedViscous
from .native_build import header_bytes, compiler_flags, locality_options

_LIBRARIES = {}


def load_library(boundary_mode='separate', viscous_config=None, sgs=None, interface_flux='rusanov',
                 anti_alias=(), quadrature_order=None, *, inviscid=False):
    source = Path(__file__).with_name('kernels')/'grouped_fused.cpp'
    flags = compiler_flags(boundary_mode, viscous_config, sgs, interface_flux, anti_alias, quadrature_order)
    if inviscid:
        flags.append('-DFR_NS_INVISCID=1')
    key = hashlib.sha256(source.read_bytes()+header_bytes()+torch.__version__.encode()+' '.join(flags).encode()).hexdigest()[:16]
    if key in _LIBRARIES:
        return _LIBRARIES[key]
    build = Path('/tmp/fr-cartesian-ns-native')/key
    build.mkdir(parents=True, exist_ok=True)
    target = build/'grouped_fused.so'
    if not target.exists():
        command = ['g++', *flags, str(source), '-o', str(target)]
        result = subprocess.run(command, capture_output=True, text=True)
        (build/'command.txt').write_text(' '.join(command)+'\n')
        (build/'build.log').write_text(result.stdout+result.stderr)
        result.check_returncode()
    lib = ctypes.CDLL(str(target))
    p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.grouped_fused.argtypes = [p, p, n, p, p, p, i, i, i, i, i, i, p, p, ctypes.c_double, i]
    lib.grouped_fused.restype = None
    lib.grouped_fused_rk.argtypes = [p, p, n, p, p, p, i, i, i, i, i, i, p, p, ctypes.c_double, i, p, ctypes.c_double, i]
    lib.grouped_fused_rk.restype = None
    lib.build_directory = str(build)
    _LIBRARIES[key] = lib
    return lib


class GroupedFused:
    def __init__(self, model, block=(4, 4, 4), *, boundary_mode='separate', group_packet=0):
        if type(group_packet) is not int or not 0 <= group_packet <= 2**31-1:
            raise ValueError('group_packet must be a nonnegative 32-bit integer')
        self.group_packet = group_packet
        self.model = model
        self.convection = GroupedConvection(model, block, boundary_mode=boundary_mode)
        self.viscous = GroupedViscous(model, block, boundary_mode=boundary_mode) if model.mu > 0 else None
        self.ldg = self.viscous  # compatibility with existing profiling callers
        conv, ldg = self.convection, self.ldg
        viscous_metadata = {}
        self.ldg_pointers = None
        self.viscous_sizes = (0, 0, 0)
        self.constants = (ctypes.c_double*8)(model.eq.gamma)
        if ldg is not None:
            if conv.groups != ldg.groups:
                raise ValueError('mismatched group partitions')
            offsets = ldg.buffers[0].tolist()
            for g in range(conv.groups):
                start, end = conv.group_offsets[g:g+2]
                bs = offsets[g][2]
                if not torch.equal(conv.buffers[1][start:end], ldg.buffers[1][bs:bs+end-start]):
                    raise ValueError('mismatched owned-cell order')
            self.ldg_pointers = (ctypes.c_void_p*len(ldg.buffers))(*(v.data_ptr() for v in ldg.buffers))
            self.constants = (ctypes.c_double*8)(*ldg.constants)
            self.viscous_sizes = (ldg.max_owned, ldg.max_active, ldg.max_primitive)
            viscous_metadata = ldg.metadata
        interface_flux = getattr(model, 'interface_flux', 'rusanov')
        self.library = load_library(boundary_mode, model.viscous_config if ldg is not None else None,
                                    getattr(model, 'sgs', None), interface_flux, model.s.anti_alias,
                                    model.s.quadrature_order, inviscid=ldg is None)
        self.shape = tuple(model.s.shape)+(5,)
        self.count = conv.count
        self.conv_pointers = (ctypes.c_void_p*len(conv.buffers))(*(v.data_ptr() for v in conv.buffers))
        self.metadata = dict(block=list(block), groups=conv.groups, group_packet=group_packet,
                             dependency_pruned_halo=viscous_metadata.get('dependency_pruned_halo', False),
                             viscous_scheme=model.viscous_scheme if ldg is not None else 'none',
                             boundary_mode=boundary_mode,
                             anti_alias=sorted(model.s.anti_alias), quadrature_order=model.s.quadrature_order,
                             sgs_filter_width=viscous_metadata.get('sgs_filter_width'),
                             sgs_filter_scale=viscous_metadata.get('sgs_filter_scale'),
                             sgs_model=viscous_metadata.get('sgs_model', 'none'), interface_flux=interface_flux,
                             scratch_bytes_per_worker=conv.scratch_bytes_per_worker+
                             viscous_metadata.get('scratch_bytes_per_worker', 0),
                             global_convection_buffer_bytes_avoided=self.count*64*5*8,
                             primitive_reuse=False,
                             **locality_options(),
                             build_directory=self.library.build_directory)

    def __call__(self, state, t=0.):
        return self.evaluate(state, t=t)

    def evaluate(self, state, *, profile=False, t=0.):
        if (state.device.type != 'cpu' or state.dtype != torch.float64 or tuple(state.shape) != self.shape
                or not state.movedim(-1, 0).is_contiguous()):
            raise ValueError('expected matching CPU float64 SoA state')
        output = torch.empty_strided(state.shape, state.stride(), dtype=state.dtype)
        timing = (ctypes.c_double*8)() if profile else None
        conv = self.convection
        self.library.grouped_fused(state.data_ptr(), output.data_ptr(), self.count,
            self.conv_pointers, self.ldg_pointers, self.constants, conv.groups, conv.max_cells,
            conv.max_faces, *self.viscous_sizes,
            timing, conv.jet_pointer, t, self.group_packet)
        return (output, list(timing)) if profile else output

    def make_rhs(self):
        return self.__call__

    def rk_stage(self, original, stage, output, pending, coefficient, combined, t=0.):
        for tensor, components in ((original, 5), (stage, 5), (output, 5), (pending, 2)):
            if (tensor.device.type != 'cpu' or tensor.dtype != torch.float64
                    or tuple(tensor.shape) != self.shape[:-1]+(components,)
                    or not tensor.movedim(-1, 0).is_contiguous()):
                raise ValueError('expected matching SoA RK fields')
        if self.metadata['local_streaming_stores'] and output.data_ptr() % 32:
            raise ValueError('streaming RK output must be 32-byte aligned')
        conv = self.convection
        self.library.grouped_fused_rk(stage.data_ptr(), output.data_ptr(), self.count,
            self.conv_pointers, self.ldg_pointers, self.constants, conv.groups, conv.max_cells,
            conv.max_faces, *self.viscous_sizes,
            original.data_ptr(), pending.data_ptr(), coefficient, int(combined), conv.jet_pointer, t,
            self.group_packet)
