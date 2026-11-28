"""Read-only model identity/asset inventory. Candidate matches are not runtime support."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def scan_revision(repo, revision, identifiers):
    """Find exact model identifiers in a pinned repository revision."""
    commit = subprocess.check_output(
        ['git', '-C', str(repo), 'rev-parse', '--verify', revision + '^{commit}'], text=True).strip()
    names = subprocess.check_output(
        ['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', commit], text=True).splitlines()
    # An exact identifier avoids accepting qwen3 as qwen3_5 or vice versa.
    pattern = re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(re.escape(x) for x in identifiers)
                         + r')(?![A-Za-z0-9_])')
    matches = []
    unreadable = []
    candidates = [p for p in names if p.startswith(('mindformers/', 'research/', 'configs/'))
                  and p.endswith(('.py', '.yaml', '.yml', '.json'))]
    for path in candidates:
        raw = subprocess.check_output(['git', '-C', str(repo), 'show', f'{commit}:{path}'])
        try:
            body = raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
        except UnicodeError as exc:
            unreadable.append({'path': path, 'error': str(exc)})
            continue
        for line_number, line in enumerate(body.splitlines(), 1):
            if pattern.search(line):
                matches.append({'path': path, 'line': line_number, 'text': line.strip()[:240]})
    return {'commit': commit, 'scanned_files': len(candidates), 'matches': matches,
            'candidate_found': bool(matches), 'unreadable': unreadable}


def inspect_assets(asset_dir, expected_type):
    """Inventory local model assets and identify missing checkpoint shards."""
    config = asset_dir / 'config.json'
    result = {'path': str(asset_dir.resolve()), 'config_present': config.is_file(),
              'expected_model_type': expected_type}
    if config.is_file():
        data = json.loads(config.read_text())
        result.update(model_type=data.get('model_type'), architectures=data.get('architectures'),
                      identity_matches=data.get('model_type') == expected_type,
                      config_sha256=sha256(config))
        text_config = data.get('text_config', data)
        result['layer_types'] = sorted(set(text_config.get('layer_types', [])))
    else:
        result['identity_matches'] = False
    files = sorted(p for p in asset_dir.rglob('*') if p.is_file()) if asset_dir.is_dir() else []
    weights = [p for p in files if p.suffix in ('.safetensors', '.ckpt')
               or p.name.startswith('pytorch_model') and p.suffix == '.bin']
    result['weight_files'] = [str(p.relative_to(asset_dir)) for p in weights]
    result['tokenizer_files'] = [p.name for p in files if p.name.startswith('tokenizer')]
    result['inventory'] = [{'path': str(p.relative_to(asset_dir)), 'bytes': p.stat().st_size,
                            'sha256': sha256(p)} for p in files]
    # If an index is present, partial shards must be distinguished from complete assets.
    missing_shards = []
    for index in files:
        if index.name.endswith('.index.json'):
            mapping = json.loads(index.read_text()).get('weight_map', {})
            for name in sorted(set(mapping.values())):
                shard = (index.parent / name).resolve()
                if not shard.is_relative_to(asset_dir.resolve()) or not shard.is_file():
                    missing_shards.append(name)
    result['missing_shards'] = missing_shards
    result['weights_present'] = bool(weights) and not missing_shards
    result['note'] = ('Presence/hash checks only; shapes, tokenizer compatibility and loadability '
                      'require runtime validation.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--identifier', action='append', required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--model-type', required=True)
    args = parser.parse_args()
    try:
        result = {'source': scan_revision(args.repo, args.source, args.identifier),
                  'target': scan_revision(args.repo, args.target, args.identifier),
                  'assets': inspect_assets(args.assets, args.model_type)}
        issues = []
        for side in ('source', 'target'):
            if result[side]['unreadable']:
                issues.append(f'{side}: unreadable files require manual review')
            if not result[side]['candidate_found']:
                issues.append(f'{side}: no exact identifier match in scanned tracked model/config files; '
                              'check custom plugins separately')
        for key in ('identity_matches', 'weights_present'):
            if not result['assets'][key]:
                issues.append('assets: ' + key + ' is false')
        result.update(state='BLOCKED' if issues else 'REQUIRES_REVIEW', issues=issues,
                      scope='Static preflight; never grants technical acceptance')
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if issues else 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({'state': 'INPUT_ERROR', 'error': str(exc)}, ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
