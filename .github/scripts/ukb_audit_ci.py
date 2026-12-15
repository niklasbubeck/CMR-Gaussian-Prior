"""Run UK Biobank's Git Audit Tool on this repository without its menu and fail if it flags anything.

The tool scans every file version of the git history (content and file names) for 7-digit numbers in the range of
UK Biobank participant identifiers. This wrapper calls the tool's own audit function on the current directory, then
reads its report and exits with 1 if there is any match.

    python .github/scripts/ukb_audit_ci.py <path to the tool's src folder> [repository url]

Only file paths and counts are printed, never the matched numbers: the log of a public repository is public. The
tool's reports stay in ukb_audit_reports/ (git-ignored) and must not be uploaded as artifacts for the same reason.
"""
import glob
import os
import subprocess
import sys
import webbrowser
from argparse import Namespace

import pandas as pd

if len(sys.argv) < 2:
    sys.exit(__doc__)
src = os.path.abspath(sys.argv[1])
url = sys.argv[2] if len(sys.argv) > 2 else 'https://github.com/local/repository'
root = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
os.chdir(root)
commits = subprocess.run(['git', 'rev-list', '--all', '--count'], capture_output=True, text=True, check=True).stdout.strip()
if subprocess.run(['git', 'rev-parse', '--is-shallow-repository'], capture_output=True, text=True).stdout.strip() == 'true':
    sys.exit('error: shallow clone. The audit needs the full history (fetch-depth: 0).')

sys.path.insert(0, src)
webbrowser.open = lambda *a, **k: False                      # the tool opens its HTML report; not on a build machine
from git_audit import audit_repository  # noqa: E402
import regex  # noqa: E402  (a requirement of the tool)
from utilities import regex_pattern  # noqa: E402

for old in glob.glob('ukb_audit_reports/*'):
    os.remove(old)
audit_repository(Namespace(git_url=url, output_fpath='./REPOSITORY_AUDIT_REPORT.csv'), working_directory=root)

reports = glob.glob('ukb_audit_reports/REPOSITORY_AUDIT_REPORT_*.csv')
if len(reports) != 1:
    sys.exit('error: the audit tool wrote no report (see its output above).')
report = pd.read_csv(reports[0])
if 'filename' not in report.columns:
    sys.exit(f'error: unexpected report (columns: {list(report.columns)}).')

content = pd.to_numeric(report['eid_occ'], errors='coerce')
report['matches'] = content.fillna(0).astype(int) + pd.to_numeric(report['filename_occ'], errors='coerce').fillna(0).astype(int)
flagged = report[report['matches'] > 0]
print(f'\nUK Biobank audit: {commits} commits, {len(report)} file versions scanned, '
      f'{int(content.isna().sum())} not readable as text (binary), {len(flagged)} flagged.')
if len(flagged):
    print('\nFlagged file versions (7-digit numbers in the participant-identifier range; the numbers are not printed):')
    for _, r in flagged.sort_values('matches', ascending=False).iterrows():
        where = 'name and content' if r['filename_occ'] and r['eid_occ'] else 'file name' if r['filename_occ'] else 'content'
        name = regex.sub(regex_pattern(), '#######', str(r['filename']))          # a match in the name is masked too
        print(f"  {str(r['commit'])[:7]}  {name}  ({int(r['matches'])} in {where})")
    print('\nIf these are participant identifiers they must leave the history, not only the latest commit. '
          'Other numbers (step counts, sizes) can be written with digit separators, e.g. 5_000_000.')
    sys.exit(1)
print('No matches.')
