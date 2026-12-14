"""Select a compressible-flow case and forward options to its solver."""
import argparse
import os
from pathlib import Path
import sys

from .les import SGS_MODELS


_CASE_ROOT = Path(__file__).resolve().parent.parent / 'case'
_DEFAULT_CASE = {2: 'naca0012', 3: 'tgv'}
_RANS_CASE = {'wilcox2006-lrn': 'channel', 'k-epsilon': 'round-jet'}
_SOLVERS = {
    (2, 'euler', 'naca0012'): ('naca0012-euler/solve.py',),
    (2, 'euler', 'ringleb'): ('-m', 'case.ringleb'),
    (2, 'euler', 'prandtl-meyer'): ('-m', 'case.prandtl_meyer'),
    (2, 'euler', 'isentropic-vortex'): ('-m', 'case.isentropic_vortex'),
    (2, 'dns', 'naca0012'): ('naca0012-ns/solve.py',),
    (2, 'dns', 'cylinder'): ('cylinder_flow/solve.py',),
    (3, 'euler', 'tgv'): ('-m', 'case.taylor_green_vortex', '--inviscid'),
    (3, 'dns', 'tgv'): ('-m', 'case.taylor_green_vortex'),
    (3, 'dns', 'channel'): ('channel-dns/long_run.py',),
    (3, 'dns', 'round-jet'): ('-m', 'case.round_jet_les', '--sgs', 'none',
                             '--output', 'results/round_jet_dns'),
    (3, 'sgs', 'tgv'): ('-m', 'case.taylor_green_vortex_les'),
    (3, 'sgs', 'channel'): ('-m', 'case.channel-les'),
    (3, 'sgs', 'round-jet'): ('-m', 'case.round_jet_les'),
    (3, 'rans', 'channel'): ('-m', 'case.channel-rans'),
    (3, 'rans', 'round-jet'): ('-m', 'case.round_jet_rans'),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog='Use -- before case-specific options. Use -- --help to see them. '
               'The RANS choices dispatch to the existing reduced channel and round-jet models.')
    parser.add_argument('--dim', type=int, choices=(2, 3), required=True)
    parser.add_argument('--equation', choices=('euler', 'ns'), required=True)
    parser.add_argument('--model', choices=('dns', 'sgs', 'rans'), help='NS model (default: dns)')
    parser.add_argument('--case', choices=sorted({case for _, _, case in _SOLVERS}))
    parser.add_argument('--sgs', choices=tuple(model for model in SGS_MODELS if model != 'none'))
    parser.add_argument('--rans-model', choices=tuple(_RANS_CASE))
    argv = list(sys.argv[1:] if argv is None else argv)
    options = []
    if '--' in argv:
        split = argv.index('--')
        options, argv = argv[split+1:], argv[:split]
    args = parser.parse_args(argv)
    if args.equation == 'euler' and args.model is not None:
        parser.error('--model applies to --equation ns')
    mode = 'euler' if args.equation == 'euler' else args.model or 'dns'
    if args.sgs is not None and mode != 'sgs':
        parser.error('--sgs requires --equation ns --model sgs')
    if args.rans_model is not None and mode != 'rans':
        parser.error('--rans-model requires --equation ns --model rans')
    if any(arg.startswith(('--inv', '--sg')) for arg in options):
        parser.error('select the equation and SGS model before --')

    rans_case = _RANS_CASE.get(args.rans_model)
    if rans_case is not None and args.case not in (None, rans_case):
        parser.error(f'RANS model {args.rans_model} requires --case {rans_case}')
    if mode == 'rans' and args.case is None and rans_case is None:
        parser.error('select the reduced RANS problem with --case or --rans-model')
    case = rans_case or args.case or _DEFAULT_CASE[args.dim]
    solver = _SOLVERS.get((args.dim, mode, case))
    if solver is None:
        cases = [name for dim, model, name in _SOLVERS if (dim, model) == (args.dim, mode)]
        supported = ', '.join(cases) if cases else 'none'
        parser.error(f'unsupported {args.dim}D {mode} case {case}; available cases: {supported}')
    if solver[0] != '-m':
        solver = (str(_CASE_ROOT / solver[0]), *solver[1:])
    if args.sgs is not None:
        solver = (*solver, '--sgs', args.sgs)
    os.execv(sys.executable, [sys.executable, *solver, *options])


if __name__ == '__main__':
    main()
