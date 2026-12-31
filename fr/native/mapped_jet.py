"""Native p=3 FR/LDG with optional SGS for the mapped round jet."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from ..hex_groups import HexGroups, pack_trace_permutations
from ..les import make_sgs
from ..modal_filter import ConcentrationModalFilter
from ..operators import operators
from .rk import advance_ssprk43
from .sgs import coefficients, compiler_flags


@lru_cache(maxsize=4)
def _library(sgs_flags=()):
    source = Path(__file__).with_suffix('.cpp')
    files = [source, *sorted(source.parent.glob('*.hpp')),
             *sorted((source.parent/'cartesian_ns'/'kernels').glob('*.hpp'))]
    flags = ['-std=c++17', '-O3', '-march=native', '-fopenmp', '-ffp-contract=fast',
             '-fno-math-errno', *sgs_flags, '-shared', '-fPIC']
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in files)
                            + ' '.join(flags).encode()).hexdigest()[:16]
    directory = Path('/tmp/fr-mapped-jet-native')/digest
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/'mapped_jet.so'
    if not target.exists():
        temporary = directory/f'mapped_jet.{os.getpid()}.so'
        result = subprocess.run(['g++', *flags, str(source), '-o', str(temporary)],
                                capture_output=True, text=True)
        (directory/'build.log').write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr)
        temporary.replace(target)
    lib = ctypes.CDLL(str(target))
    ptr, count, real, integer = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    lib.mapped_jet_rhs.argtypes = [count, ptr, ptr, ptr, real, real, real, integer, ptr,
                                   ptr, ptr, real, integer, integer, ptr]
    lib.mapped_jet_rhs.restype = integer
    lib.mapped_hex_stage.argtypes = [count, ptr, ptr, ptr, real, integer, integer]
    lib.mapped_hex_stage.restype = None
    lib.mapped_hex_modal_filter.argtypes = [count, ptr, ptr, ptr, ptr, ptr, integer, real, integer,
                                             ptr, ptr, ptr]
    lib.mapped_hex_modal_filter.restype = integer
    return lib


def _pointers(arrays):
    return (ctypes.c_void_p*len(arrays))(*(
        a.data_ptr() if torch.is_tensor(a) else a.ctypes.data for a in arrays))


def _local_group_order(count, links, weights, packet):
    """Pack strongly connected neighbors into consecutive OpenMP chunks."""
    incoming = [{} for _ in range(count)]
    adjacent = [{} for _ in range(count)]
    for (producer, reader), weight in zip(links.tolist(), weights.tolist()):
        incoming[reader][producer] = weight
        total = adjacent[producer].get(reader, 0)+weight
        adjacent[producer][reader] = adjacent[reader][producer] = total

    unused = set(range(count))
    order = []
    for seed in range(count):
        if seed not in unused:
            continue
        batch, frontier = [], {}
        cell = seed
        while True:
            batch.append(cell)
            unused.remove(cell)
            frontier.pop(cell, None)
            if len(batch) == packet or not unused:
                break
            for neighbor, weight in adjacent[cell].items():
                if neighbor in unused:
                    frontier[neighbor] = frontier.get(neighbor, 0)+weight
            cell = max(frontier, key=lambda i: (frontier[i], -i)) if frontier else min(unused)
        # Within the chunk, favor producers with the fewest unfinished inputs.
        waiting = set(batch)
        while waiting:
            cell = min(waiting, key=lambda i: (
                sum(w for j, w in incoming[i].items() if j in waiting), i))
            order.append(cell)
            waiting.remove(cell)
    return np.asarray(order, dtype=np.int64)


MAPPED_GROUP_PACKET = 8


def _deferred_interface_plan(group, packet):
    """Route the LDG dual trace from its owning group to its one reader."""
    geom = group.geometry
    sizes = np.diff(group.owned_offsets)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    other = geom.face_neighbor
    cross = (geom.tags == 0) & (owner[:, None] != owner[other // 6])
    sends = np.flatnonzero(cross & (geom.primal_inside == 0))
    receives = other.ravel()[sends]
    routes = np.zeros((geom.ne, 6), dtype=np.int64)
    # Positive slots publish; negative slots read their peer's viscous trace.
    slots = np.arange(1, len(sends)+1)
    routes.ravel()[sends] = slots
    routes.ravel()[receives] = -slots
    links, weights = np.unique(np.stack((owner[sends // 6], owner[receives // 6]), axis=1),
                               axis=0, return_counts=True)
    readers = np.r_[0, np.cumsum(np.bincount(links[:, 0], minlength=len(sizes)))]
    waits = np.bincount(links[:, 1], minlength=len(sizes))
    pending_cells = np.unique(receives // 6)
    residual_slots = np.full(geom.ne, -1, dtype=np.int64)
    residual_slots[pending_cells] = np.arange(len(pending_cells))
    viscous_traces = np.empty((len(sends), 5, 16))
    deferred_residuals = np.empty((len(pending_cells), 5, 64))
    order = _local_group_order(len(sizes), links, weights, packet)
    chunk = np.argsort(order)//packet
    same_chunk = int(weights[chunk[links[:, 0]] == chunk[links[:, 1]]].sum())
    arrays = [routes, viscous_traces, deferred_residuals,
              readers, links[:, 1].copy(), waits, residual_slots, owner[sends // 6],
              np.zeros(geom.ne, dtype=np.uint8), order]
    return arrays, (same_chunk/len(sends) if len(sends) else 0.)


def _open_face_weights(tags, cells, face, nodes, positions, nozzle_radius, shear_width):
    """Blend to the ambient Riemann flux at the endcap/side intersections."""
    tangents = [axis for axis in range(3) if axis != face//2]
    face_nodes = [x.ravel() for x in np.meshgrid(nodes, nodes, indexing='ij')]
    weight = np.ones(positions.shape[:2])
    for axis, coordinate in zip(tangents, face_nodes):
        for side, distance in enumerate(((1+coordinate)/2, (1-coordinate)/2)):
            adjoining = tags[cells, 2*axis+side]
            # Boundary patches with the same tag form one surface.
            rim = (adjoining != 0) & (adjoining != tags[cells, face])
            weight[rim] *= distance**2*(3-2*distance)
    inlet = tags[cells, face] == 4
    radius = np.linalg.norm(positions[inlet, :, 1:], axis=-1)
    nozzle = .5*(1-np.tanh((radius-nozzle_radius)/shear_width))
    # Keep the prescribed shear profile through its active region.
    ambient = np.clip((1e-3-nozzle)/(1e-3-1e-6), 0., 1.)
    weight[inlet] *= ambient**2*(3-2*ambient)
    return weight


class MappedJetStepper:
    """Grouped FR/LDG with shared viscous traces and deferred face corrections."""

    supports_retry = True

    def __init__(self, mesh, block_shapes, *, eq, pressure, shear_width, disturbance,
                 nozzle_radius, outlet, threads, modal_filter,
                 group_packet=MAPPED_GROUP_PACKET, split_geometry=False, sgs_model='wale'):
        outlet_mode = {'characteristic': 0, 'nscbc': 1, 'nscbc-3d': 2,
                       'nscbc-3d-open': 3, 'nscbc-3d-unified': 4,
                       'nscbc-3d-ambient': 5}[outlet]
        self.eq, self.threads = eq, threads
        sgs = make_sgs(sgs_model)
        self.lib = _library(tuple(compiler_flags(sgs)))
        ne = mesh.nelements
        self.shape = (ne, 4, 4, 4, 5)
        z, w, D, L, R, gl, gr = operators(3, 'cpu')
        operators_np = tuple(x.numpy() for x in (D, L, R, gl, gr))
        weights = np.einsum('i,j,k->ijk', w.numpy(), w.numpy(), w.numpy()).ravel()
        original = SimpleNamespace(ne=ne, cells=np.arange(ne),
                                   mesh=SimpleNamespace(blocks=[
                                       SimpleNamespace(shape=tuple(n+1 for n in shape))
                                       for shape in block_shapes]),
                                   J=np.empty((ne, 64)), C=np.empty((ne, 64, 3, 3)),
                                   S=np.empty((ne, 6, 16, 3)))
        tag_for = {'inlet': 4, 'outlet': 5, 'ambient': 3}
        tags = np.zeros((ne, 6), dtype=np.int64)
        for (dim, tag), name in mesh.physical_names.items():
            if dim == 2 and name in tag_for:
                tags[mesh.boundary_tags.numpy() == tag] = tag_for[name]
        other = mesh.neighbor_cell.numpy()
        if not np.array_equal(tags == 0, other >= 0):
            raise ValueError('expected inlet, outlet and ambient tags on all exterior faces')
        exterior = tags != 0
        coordinates = np.empty((np.count_nonzero(exterior), 16, 3))
        boundary_id = np.full((ne, 6), -1)
        boundary_id[exterior] = np.arange(len(coordinates))
        for start in range(0, ne, 1024):
            cells = slice(start, start+1024)
            metrics = mesh.volume_metrics(cells=cells)
            original.J[cells] = metrics.jacobian.reshape(-1, 64).numpy()
            original.C[cells] = metrics.contravariant.reshape(-1, 64, 3, 3).numpy()
            for face in range(6):
                position, vectors = mesh.face_metrics(face, cells=cells)
                original.S[cells, face] = vectors.reshape(-1, 16, 3).numpy()
                ids = boundary_id[cells, face]
                coordinates[ids[ids >= 0]] = position[ids >= 0].reshape(-1, 16, 3).numpy()
                axial = tags[cells, face] >= 4
                if np.any(axial):
                    expected = np.where(tags[cells, face][axial] == 4, -1, 1)
                    s = original.S[cells, face][axial]
                    if not np.all(s[..., 0]*expected[:, None] > 0) or np.max(np.abs(s[..., 1:])) > 1e-10:
                        raise ValueError('inlet/outlet faces must align with the physical x axis')
                    if outlet_mode == 1 and face % 2 == 0 and np.any(expected > 0):
                        raise ValueError('the acoustic outlet needs a positive reference face')
        if outlet_mode >= 2:
            open_faces = ((tags == 5) | ((outlet_mode in (3, 4)) & (tags == 3))
                          | ((outlet_mode == 4) & (tags == 4)))
            outlet_metrics = np.zeros((len(coordinates), 16, 14))
            if outlet_mode == 5:
                domain_radius = np.linalg.norm(mesh.points[:, 1:].numpy(), axis=1).max()
            for face in range(6):
                cells = np.flatnonzero(open_faces[:, face])
                if not len(cells):
                    continue
                metric = mesh.face_geometry(face, cells=torch.from_numpy(cells))
                jacobian = metric.jacobian.reshape(-1, 16).numpy()
                cofactor = metric.contravariant.reshape(-1, 16, 3, 3).numpy()
                ids = boundary_id[cells, face]
                outlet_metrics[ids, :, :9] = (cofactor/jacobian[..., None, None]).reshape(-1, 16, 9)
                axis = face//2
                volume_j = np.moveaxis(original.J[cells].reshape(-1, 4, 4, 4), axis+1, 1)
                weighted_lift = R*gr if face % 2 else -L*gl
                surface = original.S[cells, face]
                area = np.linalg.norm(surface, axis=-1)
                trace_lift = np.einsum('i,ei...->e...', weighted_lift.numpy(), 1/volume_j).reshape(-1, 16)*area
                if not np.all(np.isfinite(trace_lift) & (trace_lift > 0)):
                    raise ValueError('the acoustic outlet requires a positive finite face lift')
                outlet_metrics[ids, :, 9] = 1/trace_lift
                outlet_metrics[ids, :, 10:13] = surface/area[..., None]
                outlet_metrics[ids, :, 13] = (
                    _open_face_weights(tags, cells, face, z.numpy(), coordinates[ids],
                                       nozzle_radius, shear_width) if outlet_mode == 4 else 1.)
                if outlet_mode == 5:
                    radius = np.linalg.norm(coordinates[ids, :, 1:], axis=-1)/domain_radius
                    core = np.clip((.8-radius)/.4, 0., 1.)
                    outlet_metrics[ids, :, 13] = core**2*(3-2*core)
        faces = np.arange(ne*6).reshape(ne, 6)
        target_face = np.where(exterior, faces, other*6+mesh.neighbor_face.numpy())
        transform = mesh.face_permutations(3).numpy()[mesh.face_transform.numpy()]
        original.neighbor_points = target_face[..., None]*16+transform
        original.face_neighbor = target_face
        original.tags = tags
        original.volume = original.J @ weights
        # One lower-side primal trace per shared face, independent of group ownership.
        choose = (original.S.mean(2).sum(2) >= 0).ravel()
        forward = faces.ravel() < target_face.ravel()
        choose[target_face.ravel()[forward]] = ~choose[forward]
        original.primal_inside = choose.reshape(ne, 6).astype(np.int64)
        group = HexGroups(original)
        self.order, self.inverse = group.order, group.inverse
        geom = group.geometry
        metric = np.ascontiguousarray(geom.C.transpose(0, 2, 3, 1))
        surface = np.ascontiguousarray(geom.S.transpose(0, 1, 3, 2))
        reordered = boundary_id[group.order][geom.tags != 0]
        yz = coordinates[reordered,:,1:].transpose(0, 2, 1).ravel()
        self.jet = np.r_[pressure, shear_width, disturbance, nozzle_radius,
                         outlet_mode, float(1/(R @ gr)), (R @ D).numpy(), yz]
        self.time = np.zeros(1)
        self.inlet_time_offset = 0.
        self.scan_values = np.zeros(2)
        self.timing = np.zeros(3)
        self.jacobian = geom.J
        empty = np.empty(0)
        nb = len(reordered)
        far = np.array([1., 0., 0., 0., pressure/(eq.gamma-1)])
        self.data = [np.reciprocal(geom.J), metric, surface, geom.neighbor_points, geom.tags, geom.primal_inside,
                     *operators_np, far, empty, empty, empty, empty, geom.boundary_index,
                     np.empty((nb,16,5)), self.timing, np.array([1], dtype=np.int64),
                     np.array(coefficients(sgs)), np.cbrt(geom.volume)/4, np.zeros(3), empty, empty,
                     empty, empty, self.jet, self.time]
        if outlet_mode >= 2:
            length = float(mesh.points[:, 0].max()-mesh.points[:, 0].min())
            # Partial transverse compensation limits reflection of oblique waves.
            self.data.extend((np.ascontiguousarray(outlet_metrics[reordered]),
                              np.r_[.25/length, .25, (L @ D).numpy()]))
        # The shared kernel's optional mortar slots must be actual null pointers.
        self.data_ptr = _pointers(self.data)
        self.data_ptr[25] = self.data_ptr[26] = None
        sizes = np.array([len(group.records), group.max_scratch_doubles, 0,
                          int(group_packet > 0), group_packet, 1, 0], dtype=np.int64)
        indices, constants, masks = empty, empty, empty
        self.cartesian_cells = 0
        if split_geometry:
            # Cylinder reference axes are ordered (y, z, x).
            cycle = (1, 2, 0)
            cofactor = geom.C[:, 0, np.arange(3), cycle]
            rect = (cofactor > 0).all(axis=1)
            for a, x in enumerate(cycle):
                rect &= np.isclose(geom.C[:, :, a, x], cofactor[:, a, None],
                                   rtol=2e-12, atol=1e-13).all(axis=1)
                for d in set(range(3))-{x}:
                    rect &= (np.abs(geom.C[:, :, a, d]) <= 1e-13).all(axis=1)
            rect &= np.isclose(geom.J, geom.J[:, :1], rtol=2e-12, atol=1e-13).all(axis=1)
            self.cartesian_cells = int(rect.sum())
            if self.cartesian_cells:
                indices = np.where(rect, -1, np.arange(ne, dtype=np.int64))
                constants = np.zeros((ne, 8))
                constants[rect, 1] = 1/geom.J[rect, 0]
                constants[rect, 2:5] = cofactor[rect]
                constants[rect, 5:] = cofactor[rect]*constants[rect, 1:2]
                masks = np.full(ne, 511, dtype=np.int64)
        self.plan = [*group.arrays, np.empty((threads, group.max_scratch_doubles)),
                     np.empty((nb,5,16)), np.empty((nb,6,16)), empty, empty, sizes,
                     group.shared_sources, group.owned_offsets, group.shared_peers, indices, constants,
                     pack_trace_permutations(geom.neighbor_points), masks]
        packet = group_packet if group_packet > 0 else (len(group.records)+threads-1)//threads
        interfaces, same_chunk = _deferred_interface_plan(group, packet)
        self.plan.extend(interfaces)
        self.plan_ptr = _pointers(self.plan)
        if not self.cartesian_cells:
            self.plan_ptr[17] = None
        self.metadata = group.metadata
        self.metadata['group_packet'] = group_packet
        self.metadata['deferred_buffer_bytes'] = sum(buffer.nbytes for buffer in self.plan[22:24])
        self.metadata['interface_chunk_fraction'] = same_chunk
        self._rhs_buffer = self._stage_a = self._stage_b = None
        self._scanned = None
        self.filter = None
        if modal_filter:
            closure = ConcentrationModalFilter(.1, 36., 2)
            matrix, sensor = closure.matrices(SimpleNamespace(z=z, D=D, p=3))
            self.filter = weights, matrix, sensor, np.zeros(4), np.zeros(ne), np.zeros(ne,dtype=np.int64)

    def deferred_work(self):
        """Count faces and cells suspended in the latest successful evaluation."""
        masks = self.plan[29]
        return int(np.count_nonzero(np.unpackbits(masks))), int(np.count_nonzero(masks))

    def _evaluate(self, state, t, *, original=None, target=None, dt=0., stage=-1,
                  scan_stage=False):
        self.time[0] = t+self.inlet_time_offset
        status = self.lib.mapped_jet_rhs(
            self.shape[0], state.data_ptr(), self._rhs_buffer.data_ptr(), self.data_ptr,
            self.eq.gamma, self.eq.mu, self.eq.prandtl, self.threads, self.scan_values.ctypes.data,
            None if original is None else original.data_ptr(),
            None if target is None else target.data_ptr(), dt, stage, int(scan_stage), self.plan_ptr)
        return status == 0

    def _check(self, state):
        if (state.shape != self.shape or state.dtype != torch.float64 or state.device.type != 'cpu'
                or not state.movedim(-1, 0).is_contiguous()):
            raise ValueError(f'expected mapped CPU FP64 SoA state {self.shape}')

    def _limit(self, cfl):
        adv, visc = self.scan_values
        if not (np.isfinite(self.scan_values).all() and adv > 0 and visc > 0):
            return False, float('nan')
        return True, float(min(cfl/(7*adv), cfl/(256*visc)))

    def scan(self, state, cfl, *, t=0.):
        self._check(state)
        if self._rhs_buffer is None:
            self._rhs_buffer = torch.empty_like(state)
            self._stage_a = torch.empty_like(state)
            self._stage_b = torch.empty_like(state)
        if not self._evaluate(state, t):
            return False, float('nan')
        self._scanned = state.data_ptr(), t
        return self._limit(cfl)

    def _filter(self, state):
        if self.filter is None:
            return True, False
        weights, matrix, sensor, stats, strength, hits = self.filter
        status = self.lib.mapped_hex_modal_filter(
            self.shape[0], state.data_ptr(), self.jacobian.ctypes.data, weights.ctypes.data,
            matrix.ctypes.data, sensor.ctypes.data, 1, .1, self.threads, stats.ctypes.data,
            strength.ctypes.data, hits.ctypes.data)
        return status == 0, stats[0] > 0

    def advance_finish(self, state, t, dt, cfl, *, out):
        """Return a smaller retry step after a filtered trial fails or exceeds its CFL."""
        self._check(state)
        self._check(out)
        if out.data_ptr() == state.data_ptr():
            raise ValueError('RK output aliases its input')
        if self._scanned != (state.data_ptr(), t) and not self.scan(state, cfl, t=t)[0]:
            return out, False, float('nan')
        self._scanned = None
        a, b = self._stage_a, self._stage_b
        filtered = False
        retry_dt = float('nan')

        def advance_stage(original, source, target, stage, stage_time, _coefficient, _blend):
            nonlocal filtered, retry_dt
            if stage == 0:
                self.lib.mapped_hex_stage(original.numel(), original.data_ptr(), target.data_ptr(),
                                           self._rhs_buffer.data_ptr(), dt, stage, self.threads)
            else:
                valid = self._evaluate(source, stage_time, original=original, target=target,
                                       dt=dt, stage=stage, scan_stage=filtered)
                if not valid:
                    return False
                # Filtering can increase the advective and SGS viscous rates.
                if filtered:
                    valid, limit = self._limit(cfl)
                    if not valid:
                        return False
                    if dt > limit*(1.+1e-12):
                        retry_dt = min(.5*dt, .9*limit)
                        return False
            valid, changed = self._filter(target)
            filtered |= changed
            return valid

        if not advance_ssprk43(state, t, dt, (a, b, a, out), advance_stage):
            if filtered and not np.isfinite(retry_dt):
                retry_dt = .5*dt
            return out, False, retry_dt
        valid, next_dt = self.scan(out, cfl, t=t+dt)
        if not valid and filtered:
            next_dt = .5*dt
        return out, valid, next_dt
