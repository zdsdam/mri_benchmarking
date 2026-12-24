"""Benchmark runner. Use reproduce for the archived results, analyze for new fits."""
import argparse
import json
from pathlib import Path
from . import ROOT, LABELS, NETWORKS, MODES, SEEDS


def main(argv=None):
    # Define the commands that reproduce archived scores or run the image workflow.
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage',required=True)
    sub.add_parser('reproduce',help='Rebuild numerical results from the bundled scores')
    sub.add_parser('analyze',help='Analyze a complete independent rerun')
    sub.add_parser('smoke', help='Check the image workflow on a small ReMIND subset').add_argument('source', type=Path)
    sub.add_parser('geometry', help='Regenerate Dice and HD95 from the original matched fits').add_argument('--gpu-id', type=int, default=-1)
    sub.add_parser('prepare').add_argument('source',type=Path)
    # Share protocol selection across stages and add options specific to training or scoring.
    for stage in ('segment','train','score'):
        part = sub.add_parser(stage)
        part.add_argument('--protocol',choices=MODES)
        if stage=='segment':
            continue
        choices = list(NETWORKS) if stage=='train' else ['E0',*NETWORKS,'SMORE']
        part.add_argument('models',nargs='+',choices=choices,help=str(LABELS))
        part.add_argument('--revised',action='store_true',help='Leaky decoder repeat for E2 and E3')
        if stage=='train':
            part.add_argument('--seed',type=int,choices=SEEDS)
        else:
            part.add_argument('--gpu-id',type=int,default=-1,help='CUDA device for SMORE only')
    args = parser.parse_args(argv)

    # Replay depends only on NumPy. Never merge new scores with archived predictions.
    if args.stage in ('reproduce','analyze'):
        from .report import summarize
        if args.stage=='reproduce':
            summarize(ROOT/'replay')
            from .geometry_report import summarize as summarize_geometry
            summarize_geometry(ROOT/'replay')
        else:
            summarize(ROOT/'analysis',sorted((ROOT/'scores').glob('*.csv')))
        return
    # Load image dependencies only for stages that process scans.
    if args.stage == 'smoke':
        from .geometry import smoke
        smoke(args.source)
        return
    if args.stage == 'geometry':
        from .geometry import run
        run(args.gpu_id)
        return
    if args.stage=='prepare':
        from .prepare import convert
        convert(args.source)
        return

    # Validate the requested protocol before starting expensive work.
    if args.stage!='segment':
        if args.revised and set(args.models)-{'E2','E3'}:
            parser.error('The decoder repeat only includes E2 and E3.')
        if 'SMORE' in args.models and args.protocol!='thick':
            parser.error('SMORE requires --protocol thick.')
        if len(set(args.models))!=len(args.models):
            parser.error('Duplicate method.')
    # Use the configuration produced by preparation for every requested protocol.
    from .run import fit, guidance, score
    cfg = json.loads((ROOT/'config.json').read_text())
    variant = 'revised' if getattr(args,'revised',False) else 'original'
    for mode in ([args.protocol] if args.protocol else MODES):
        if args.stage=='segment':
            guidance(cfg,mode)
        # Train each requested model independently for each selected seed.
        elif args.stage=='train':
            for name in args.models:
                for seed in ([args.seed] if args.seed else SEEDS):
                    fit(cfg,variant,mode,name,seed)
        else:
            score(cfg,mode,variant,args.models,args.gpu_id)


if __name__=='__main__':
    main()
