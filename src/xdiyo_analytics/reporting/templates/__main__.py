"""python -m xdiyo_analytics.reporting.templates tickets|curves|portfolio MANIFEST -o DIR"""
import argparse
from . import build_tickets, build_curves, build_portfolio


def main():
    parser = argparse.ArgumentParser(description='Render exported evidence offline; no model or experiment execution.')
    parser.add_argument('format', choices=['tickets', 'curves', 'portfolio', 'saved'])
    parser.add_argument('manifest', nargs='+')
    parser.add_argument('--preset', choices=['saved', 'evidence', 'euro13', 'gat_heads'])
    parser.add_argument('--config', help='Separate xdiyo.report/v1 JSON')
    parser.add_argument('-o', '--output', required=True, help='New HTML file for saved, empty directory otherwise')
    args = parser.parse_args()
    try:
        if args.format == 'saved':
            from ..saved import report_from_saved
            report = report_from_saved(args.manifest, args.config, preset=args.preset)
            html = report.to_html()
            with open(args.output, 'x', encoding='utf-8', newline='') as target:
                target.write(html)
            print(args.output)
            return
        if len(args.manifest) != 1 or args.config or args.preset:
            parser.error("Template reports accept a single manifest.")
        builder = {'tickets': build_tickets, 'curves': build_curves, 'portfolio': build_portfolio}[args.format]
        print(builder(args.manifest[0], args.output))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'Cannot build report: {error}\n')


if __name__ == '__main__':
    main()
