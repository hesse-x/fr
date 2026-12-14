"""Time complete steps of the compressible-flow cases on CPU."""
import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from .cartesian_mesh import CartesianMesh
from .gmsh import generate_mesh
from .native.cartesian_ns.runtime import configure_cpu_memory_reuse
from .time import ssprk43


_CASE_ROOT = Path(__file__).resolve().parent.parent / 'case'


def cartesian_euler(_directory, quick, case):
    module = import_module(f'case.{case}')
    if case == 'isentropic_vortex':
        grid = module.IsentropicVortexCase(n=8 if quick else 64, p=3)
        state = grid.initial
    elif case == 'ringleb':
        grid = module.RinglebCase(n=8 if quick else 32, p=3)
        state = grid.exact
    else:
        grid = module.PrandtlMeyerCase(n=8 if quick else 32, p=3)
        state = grid.exact
    time, cfl = 0., .15

    def advance():
        nonlocal state, time
        dt = grid.timestep(state, cfl)
        state = ssprk43(grid.rhs, state, time, dt)
        if not grid.equation.valid(state):
            raise RuntimeError(f'nonphysical {case} state')
        time += dt
        return dt

    return advance, dict(backend='torch', cells=grid.cells, dim=2, p=grid.p, cfl=cfl)


def curved_2d(directory, quick, case, mode):
    is_cylinder = case == 'cylinder_flow'
    package = 'case.cylinder_flow' if is_cylinder else 'case.naca0012-euler'
    geometry = import_module(f'{package}.structured_mesh').geometry
    geo = directory/f'{case}.geo'
    mesh = geo.with_suffix('.msh')
    if not mesh.exists():
        settings = {}
        if quick:
            settings = (dict(circumferential=6, radial=4, upstream_cells=6, downstream_cells=10, outer_cells=6)
                        if is_cylinder else dict(surface_cells=6, radial=5, downstream_cells=10, outer_cells=6))
        geo.write_text(geometry(**settings))
        generate_mesh(geo, mesh)
    if is_cylinder:
        from case.cylinder_flow.native import NativeCylinder
        model = NativeCylinder(mesh, p=3)
        state = model.initial_state()
    else:
        model_type = import_module(f'case.naca0012-{mode}.native').NativeAirfoil
        model = model_type(mesh, p=3, quadrature_order=6)
        state = model.far.expand(model.s.ndof, 4).clone()
    cfl = state.new_tensor(.2)
    if mode == 'euler':
        step = model.make_step('ssprk43', 'global')

        def advance():
            nonlocal state
            state, dt = step(state, cfl)
            if not model.valid(state):
                raise RuntimeError(f'nonphysical {case} state')
            return float(dt.min())
    else:
        step = model.make_step_with_rhs('global')
        rhs = model.rhs(state)

        def advance():
            nonlocal state, rhs
            state, dt, rhs = step(state, cfl, rhs)
            if not model.valid(state):
                raise RuntimeError(f'nonphysical {case} state')
            return float(dt.min())
    return advance, dict(backend='native-curved-2d', cells=model.s.blocks[0]['ne'], dim=2,
                         p=model.s.p, quadrature=model.s.fw.numel(), cfl=float(cfl),
                         mach=model.mach, sgs='none', viscosity=getattr(model, 'viscous_scheme', 'none'))


def native_steps(model, cfl, backend, *, constant_mass_flux=False, group_packet=None):
    mapped = backend == 'native-hex-p3'
    if mapped:
        step = model.make_stepper(backend, group_packet=group_packet)
    else:
        step = model.make_stepper(backend, constant_mass_flux=constant_mass_flux)
    state = model.soa(model.initial())
    output = torch.empty_like(state) if mapped else None
    time = 0.
    valid, next_dt = step.scan(state, cfl, t=time)
    if not valid:
        raise RuntimeError('nonphysical initial state')

    def advance():
        nonlocal state, time, next_dt, output
        while True:
            dt = next_dt
            candidate, valid, next_dt = step.advance_finish(state, time, dt, cfl, out=output)
            if valid:
                if mapped:
                    output = state
                state, time = candidate, time+dt
                return dt
            if not mapped or not 0 < next_dt < dt:
                raise RuntimeError('nonphysical state after a complete RK step')

    return advance


def tgv(_directory, quick, mode):
    from case.taylor_green_vortex.solve import TaylorGreenVortex
    from case.taylor_green_vortex_les.solve import TaylorGreenVortexLES

    cells = (4 if quick else 32,)*3
    if mode == 'sgs':
        model = TaylorGreenVortexLES(cells, sgs_model='vreman')
    else:
        model = TaylorGreenVortex(cells, inviscid=mode == 'euler')
    cfl = .3 if mode == 'sgs' else .8
    return native_steps(model, cfl, 'native-p3'), dict(
        backend='native-p3', cells=cells, dim=3, p=3, cfl=cfl, mach=.3, reynolds=1600. if mode != 'euler' else None,
        sgs=getattr(model, 'sgs_model', 'none'))


def channel(_directory, quick, mode):
    les = mode == 'sgs'
    name = 'channel-les' if les else 'channel-dns'
    module = import_module(f'case.{name}.solve' if les else f'case.{name}.channel')
    model_type = module.ChannelLES if les else module.Channel
    mesh = None if quick else CartesianMesh.read(_CASE_ROOT/name/'mesh/default.json')
    cells = (8, 8, 8) if quick else mesh.cells
    options = dict(sgs_model='wale', modal_filter='hifiles') if les else {}
    re_tau, cfl = (180., .3) if les else (178.12, 1.2)
    model = model_type(cells, mesh=mesh, re_tau=re_tau, mach=.3, forcing=0.,
                       lengths=(4*math.pi, 4*math.pi/3), bulk_velocity=15.67873098359455, **options)
    return native_steps(model, cfl, 'native-p3',
                        constant_mass_flux=True), dict(
        backend='native-p3', cells=cells, dim=3, p=3, cfl=cfl, mach=.3, re_tau=re_tau,
        sgs=getattr(model, 'sgs_model', 'none'), modal_filter='hifiles' if les else 'none')


def round_jet(directory, quick, mode):
    from case.round_jet_les.generate_tanh_mesh import load_case_config, write_mesh
    from case.round_jet_les.mapped import MappedRoundJetLES

    config = load_case_config()
    mesh = directory/'jet.msh'
    if not mesh.exists():
        geometry = config['mesh']
        if quick:
            geometry = dict(geometry, edges=[0., .5, 1., 1.5, 2.], radius=2.,
                            circumferential_cells=12, radial_cells=2)
        write_mesh(mesh, **geometry)
    solver = config['solver']
    settings = {name: solver[name] for name in
                ('reynolds', 'mach', 'shear_width', 'disturbance', 'modal_filter', 'outlet', 'initial_flow')}
    sgs = solver['sgs_model'] if mode == 'sgs' else 'none'
    model = MappedRoundJetLES(mesh, sgs_model=sgs, **settings)
    backend, cfl, packet = 'native-hex-p3', solver['cfl'], solver['group_packet']
    return native_steps(model, cfl, backend, group_packet=packet), dict(
        backend=backend, cells=model.mesh.nelements, dim=3, p=3, cfl=cfl, sgs=sgs, group_packet=packet, **settings)


_WORKLOADS = {
    'isentropic-vortex': (cartesian_euler, ('isentropic_vortex',)),
    'ringleb': (cartesian_euler, ('ringleb',)),
    'prandtl-meyer': (cartesian_euler, ('prandtl_meyer',)),
    'naca0012-euler': (curved_2d, ('naca0012', 'euler')),
    'naca0012-dns': (curved_2d, ('naca0012', 'ns')),
    'cylinder-dns': (curved_2d, ('cylinder_flow', 'ns')),
    'tgv-euler': (tgv, ('euler',)),
    'tgv-dns': (tgv, ('dns',)),
    'tgv-sgs': (tgv, ('sgs',)),
    'channel-dns': (channel, ('dns',)),
    'channel-sgs': (channel, ('sgs',)),
    'round-jet-dns': (round_jet, ('dns',)),
    'round-jet-sgs': (round_jet, ('sgs',)),
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=_WORKLOADS, action='append', help='case to time; repeat for multiple cases')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--steps', type=int, default=10, help='accepted steps per repeat')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--quick', action='store_true', help='use small meshes for a smoke run')
    parser.add_argument('--output', type=Path, help='write a JSON report')
    args = parser.parse_args()
    if min(args.threads, args.steps, args.repeats) < 1 or args.warmup < 0:
        parser.error('positive threads, steps and repeats; nonnegative warmup required')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cpuinfo = Path('/proc/cpuinfo')
    cpu_model = next((line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                      if line.startswith('model name')), platform.machine()) if cpuinfo.is_file() else platform.machine()
    report = dict(cpu_model=cpu_model, platform=platform.platform(), torch_version=torch.__version__,
                  affinity=sorted(os.sched_getaffinity(0)), threads=args.threads, dtype='float64',
                  allocator=configure_cpu_memory_reuse(), warmup=args.warmup, steps=args.steps,
                  repeats=args.repeats, quick=args.quick, cases=[])
    print(f'{"case":22} {"backend":15} {"cells":>8} {"points":>10} {"ms/step":>10} {"ns/point":>10}', flush=True)
    with TemporaryDirectory(prefix='fr-fluid-bench-') as directory:
        for name in dict.fromkeys(args.case or _WORKLOADS):
            build, options = _WORKLOADS[name]
            advance, settings = build(Path(directory), args.quick, *options)
            for _ in range(args.warmup):
                advance()
            durations = []
            for _ in range(args.repeats):
                started = perf_counter()
                for _ in range(args.steps):
                    last_dt = advance()
                durations.append((perf_counter()-started)*1000/args.steps)
            cells = settings['cells']
            elements = cells if isinstance(cells, int) else math.prod(cells)
            points = elements*(settings['p']+1)**settings['dim']
            milliseconds = median(durations)
            ns_per_point = milliseconds*1e6/points
            row = dict(case=name, **settings, elements=elements, points=points,
                       ms_per_step=milliseconds, ns_per_point=ns_per_point,
                       samples_ms_per_step=durations, last_dt=last_dt)
            report['cases'].append(row)
            print(f'{name:22} {row["backend"]:15} {elements:8d} {points:10d} '
                  f'{milliseconds:10.3f} {ns_per_point:10.2f}', flush=True)
            del advance
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
