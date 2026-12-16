"""Future B launcher delta only; no changes to any frozen failed Engine packet."""
import copy
from pathlib import Path
import re
import stat


def isolated_environment(config, packet_root):
    root = Path(packet_root).resolve()
    temporary = root / 'runtime-tmp'
    assert not temporary.is_relative_to(Path(config['core_file']).resolve().parent)
    assert not temporary.is_relative_to(Path(config['environment']['JITTOR_HOME']).resolve())
    environment = copy.deepcopy(config['environment'])
    environment['TMPDIR'] = str(temporary)
    # All existing Core/source/device settings remain byte-for-byte identical.
    assert all(environment[k] == v for k, v in config['environment'].items() if k != 'TMPDIR')
    return environment, dict(root=str(temporary), create_mode=0o700,
        allowed_new_name_regex=r'vllm_dist_[0-9a-f]{32}',
        source='original vllm.utils.network_utils.get_file_store_init_method',
        file_type='regular SQLite FileStore; original bytes retained',
        existing_files='Never overwrite/delete; bind the actual prior snapshot',
        other_runtime_outputs='Not blanket-approved by this FileStore allowance')


def validate_new_filestore(path, policy, uid):
    path = Path(path)
    assert not path.is_symlink()
    assert path.resolve().parent == Path(policy['root']).resolve()
    assert re.fullmatch(policy['allowed_new_name_regex'], path.name)
    info = path.stat()
    assert stat.S_ISREG(info.st_mode) and info.st_uid == uid
    with path.open('rb') as stream:
        assert stream.read(16) == b'SQLite format 3\x00'
    return dict(path=str(path), bytes=info.st_size, inode=info.st_ino,
                source='original runtime FileStore; no mock/fixture accepted as device evidence')


def validate_exact_model_download_lock(path, policy, uid):
    import hashlib
    path=Path(path)
    assert policy['model_id']=='/beegfs/home/tuser028/models/qwen/Qwen3-0.6B'
    assert hashlib.sha256(Path(policy['source']).read_bytes()).hexdigest()==policy['source_sha256']
    model=policy['model_id'].replace('/','-')
    name=hashlib.sha256(model.encode()).hexdigest()+model+'.lock'
    assert policy['basename']==name and path.name==name
    assert not path.is_symlink() and path.resolve().parent==Path(policy['root']).resolve()
    info=path.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_uid==uid and info.st_nlink==1 and info.st_size==0
    assert hashlib.sha256(path.read_bytes()).hexdigest()==policy['empty_sha256']
    return dict(path=str(path),inode=info.st_ino,bytes=0,source=policy['source'],source_sha256=policy['source_sha256'],source_function='get_lock',model_id=policy['model_id'])
