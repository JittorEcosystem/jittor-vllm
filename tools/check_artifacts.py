#!/usr/bin/env python3
"""Audit independent wheel/sdist boundaries without importing Jittor."""
import argparse
import configparser
from email.parser import Parser
from pathlib import Path
from io import StringIO
import tarfile
import tomllib
import tokenize
import zipfile

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = {'jittor_vllm'}
SOURCE_ROOTS = ('jittor_vllm', 'tests', 'tools', 'docs', 'examples',
                'requirements', 'support')
SOURCE_SUFFIXES = {'.py', '.md', '.json', '.toml', '.txt', '.in', '.sh'}
MARLIN_FILES = ('launch.cuh', 'marlin_template.h', 'marlin.cuh', 'marlin_dtypes.cuh',
                'dequant.h', 'marlin_mma.h', 'scalar_type.hpp', 'LICENSE')


def runtime_data_paths():
    return {'jittor_vllm/csrc/marlin/' + name for name in MARLIN_FILES}



def runtime_paths():
    return {p.relative_to(ROOT).as_posix()
            for p in (ROOT / 'jittor_vllm').rglob('*.py')
            if 'tests' not in p.relative_to(ROOT).parts
            and p.name != 'conftest.py' and not p.name.startswith('test_')}


def source_paths():
    selected = {'README.md', 'README.en.md', 'LICENSE.txt', 'compatibility.json',
                'pyproject.toml', 'setup.py', 'MANIFEST.in', 'AGENTS.md'}
    for directory in SOURCE_ROOTS:
        selected.update(p.relative_to(ROOT).as_posix()
                        for p in (ROOT / directory).rglob('*')
                        if p.is_file() and p.suffix in SOURCE_SUFFIXES
                        and '__pycache__' not in p.parts)
    selected.update(p.relative_to(ROOT).as_posix() for p in (ROOT / 'upstream').rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts)
    selected.update(runtime_data_paths())
    return selected


def validate_runtime_dependencies(declared, metadata_requirements):
    """Compare PEP 508 dependencies, not wheel writer whitespace or old pins."""
    expected = {Requirement(value) for value in declared}
    actual = set()
    for value in metadata_requirements:
        requirement = Requirement(value)
        # Extras are separately declared in pyproject's optional-dependencies.
        # Preserve all base markers, including ones false on this host: this
        # audits metadata for every installation, not just today's Python.
        if requirement.marker is not None and any(
                token.type == tokenize.NAME and token.string == "extra"
                for token in tokenize.generate_tokens(StringIO(str(requirement.marker)).readline)):
            continue
        actual.add(requirement)
    if actual != expected:
        raise ValueError('wheel runtime dependencies differ from pyproject: missing=%s unexpected=%s' %
                         (sorted(str(item) for item in expected - actual),
                          sorted(str(item) for item in actual - expected)))


def audit_wheel(path):
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        code = {n for n in names if n.endswith('.py')}
        if code != runtime_paths():
            raise ValueError('wheel Python inventory differs: missing=%s unexpected=%s' %
                             (sorted(runtime_paths() - code), sorted(code - runtime_paths())))
        missing_data = runtime_data_paths() - names
        if missing_data:
            raise ValueError('wheel omits Marlin runtime sources: %r' % sorted(missing_data))
        for name in runtime_data_paths():
            if archive.read(name) != (ROOT / name).read_bytes():
                raise ValueError('wheel Marlin source differs from maintained file: ' + name)
        forbidden = [n for n in names if '/tests/' in n or n.endswith('/conftest.py')
                     or '__pycache__' in n or n.startswith(('tests/', 'examples/', 'tools/'))]
        if forbidden:
            raise ValueError('development content in wheel: %r' % forbidden)
        metadata_names = [n for n in names if n.endswith('.dist-info/METADATA')]
        if len(metadata_names) != 1:
            raise ValueError('expected one wheel METADATA')
        metadata = Parser().parsestr(archive.read(metadata_names[0]).decode())
        if metadata['Name'] != 'jittor-vllm' or metadata['Version'] != tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['version']:
            raise ValueError('unexpected package name/version')
        declared = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
        validate_runtime_dependencies(declared.get('dependencies', []),
                                      metadata.get_all('Requires-Dist', []))
        entry_name = metadata_names[0].rsplit('/', 1)[0] + '/entry_points.txt'
        config = configparser.ConfigParser()
        config.read_string(archive.read(entry_name).decode())
        if set(config['jittor.module_patches']) != ENTRY_POINTS:
            raise ValueError('adapter entry-point inventory changed')
        for group, expected in declared.get('entry-points', {}).items():
            if group not in config or dict(config[group]) != expected:
                raise ValueError('wheel entry-point values differ: ' + group)
        if dict(config['console_scripts']) != declared.get('scripts', {}):
            raise ValueError('wheel command entry points differ from pyproject')
    return len(code)


def audit_sdist(path):
    with tarfile.open(path, 'r:gz') as archive:
        names = set()
        for entry in archive.getmembers():
            if entry.issym() or entry.islnk():
                raise ValueError('unexpected source archive link: ' + entry.name)
            if not entry.isfile():
                continue
            parts = entry.name.split('/', 1)
            if len(parts) != 2 or '..' in Path(parts[1]).parts:
                raise ValueError('invalid source member: ' + entry.name)
            names.add(parts[1])
    missing = source_paths() - names
    if missing:
        raise ValueError('sdist omits maintained source: %r' % sorted(missing))
    polluted = [n for n in names if '__pycache__' in n or n.endswith(('.pyc', '.log', '.whl'))]
    if polluted:
        raise ValueError('generated state in sdist: %r' % polluted)
    return len(names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact_directory', type=Path)
    args = parser.parse_args(argv)
    wheels = list(args.artifact_directory.glob('jittor_vllm-*.whl'))
    sources = list(args.artifact_directory.glob('jittor_vllm-*.tar.gz'))
    if not sources:
        sources = list(args.artifact_directory.glob('jittor-vllm-*.tar.gz'))
    if len(wheels) != 1 or len(sources) != 1:
        parser.error('use a clean directory with exactly one adapter wheel and one sdist')
    print('wheel: %d runtime Python files, no tests or conftest' % audit_wheel(wheels[0]))
    print('sdist: %d members; tests, fixtures, docs, examples and support records present' % audit_sdist(sources[0]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
