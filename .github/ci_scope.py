"""Select and validate the narrow documentation path of CPU regression."""

import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ('AGENTS.md', 'REPO.md')
DOC_PATHS = {path.encode() for path in DOCS}
COMMIT = re.compile(r'[0-9a-f]{40}')
FILE_MODIFICATION = re.compile(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M')
# The repository uses angle brackets for inline destinations containing spaces.
INLINE_LINK = re.compile(r'\]\(\s*(?:<([^>\n]+)>|([^\s<>()]+))(?=[)\s])')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, timeout=30)


def docs_only(diff):
    if not diff.endswith(b'\0'):
        return False
    entries = diff[:-1].split(b'\0')
    return len(entries) % 2 == 0 and all(
        FILE_MODIFICATION.fullmatch(status) and path in DOC_PATHS
        for status, path in zip(entries[::2], entries[1::2])
    )


def select_scope(env):
    if (env.get('GITHUB_EVENT_NAME') != 'pull_request' or env.get('BASE_REF') != 'dev'
            or not env.get('GITHUB_REPOSITORY')
            or env.get('HEAD_REPOSITORY') != env['GITHUB_REPOSITORY']):
        return 'full'
    base, head = env.get('BASE_SHA', ''), env.get('HEAD_SHA', '')
    if not all(COMMIT.fullmatch(sha) for sha in (base, head)):
        return 'full'
    try:
        if git('rev-list', '--parents', '-n', '1', 'HEAD').split()[1:] != [base.encode(), head.encode()]:
            return 'full'
        args = ('diff', '--raw', '-z', '--no-renames')
        if docs_only(git(*args, f'{base}...{head}')) and docs_only(git(*args, f'{base}..HEAD')):
            return 'docs'
    except (OSError, subprocess.SubprocessError) as error:
        print(f'Could not verify the PR diff, running full CPU checks: {error}')
    return 'full'


def check_docs(base):
    if not COMMIT.fullmatch(base):
        raise ValueError('Missing verified diff base for documentation checks')
    git('diff', '--check', f'{base}..HEAD')
    missing = []
    for name in DOCS:
        text = (ROOT / name).read_text(encoding='utf-8')
        for bracketed, plain in INLINE_LINK.findall(text):
            link = bracketed or plain
            destination = urlsplit(link)
            if destination.scheme or destination.netloc or not destination.path:
                continue
            path = (ROOT / unquote(destination.path).lstrip('/')).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                missing.append(f'{name}: {link}')
    if missing:
        print('Unresolved repository links:\n' + '\n'.join(missing), file=sys.stderr)
    return bool(missing)


if __name__ == '__main__':
    if sys.argv[1:] == ['--check-docs']:
        raise SystemExit(check_docs(os.environ.get('BASE_SHA', '')))
    scope = select_scope(os.environ)
    print(f'CPU check scope: {scope}')
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
        print(f'scope={scope}', file=output)
