"""Real stdlib/filesystem metadata controls; no Tensor/Core/runtime substitutes.

Restored unchanged from the reviewed f80 parser-cache tests. These temporary
metadata directories are explicit Host controls, not formal installed releases.
"""
import hashlib
import base64
from importlib import metadata
import sys
import pytest
from jittor_vllm import acl_doctor

@pytest.fixture
def provider_wheel(tmp_path, monkeypatch):
    """Real metadata/RECORD fixture bytes, not native execution evidence."""
    site = tmp_path / "provider-site"
    site.mkdir()
    monkeypatch.setattr(acl_doctor.sysconfig, "get_path", lambda name: str(site))
    def create(name, files):
        info = site / (name.replace("-", "_") + "-2.0.2.dist-info")
        info.mkdir()
        (info / "METADATA").write_text("Name: %s\nVersion: 2.0.2\n" % name)
        (info / "WHEEL").write_text("Wheel-Version: 1.0\n")
        record = []
        for relative, raw in files.items():
            source = site / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(raw)
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            record.append("%s,sha256=%s,%d\n" % (relative, digest, len(raw)))
        (info / "RECORD").write_text("".join(record))
        return site, info
    return create

# Real filesystem metadata controls below are not installed-release or device
# acceptance. The original owner/placement tests above remain unchanged.
def test_live_name_cache_reuses_only_unchanged_parsing(provider_wheel, monkeypatch):
    site, _ = provider_wheel("jittor", {"jittor/probe.py": b"source"})
    other = site / "unrelated.dist-info"
    other.mkdir()
    (other / "METADATA").write_text("Name: unrelated\nVersion: 1\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    original = metadata.PathDistribution.metadata.fget
    reads = []
    def read(dist):
        reads.append(dist)
        return original(dist)
    monkeypatch.setattr(metadata.PathDistribution, "metadata", property(read))
    assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == 1
    first = len(reads)
    assert first == 2
    assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == 1
    assert len(reads) == first
    (other / "METADATA").write_text("Name: jittor\nVersion: 1\n")
    assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == 2
    assert len(reads) == first + 1


@pytest.mark.parametrize("fault", [
    "duplicate_disguised", "changed_unrelated_name", "same_size_restored_mtime",
    "renamed_metadata_directory", "new_root", "deleted_metadata", "pkg_info_fallback",
    "name", "version", "no_wheel", "record", "source", "source_symlink",
    "metadata_symlink", "legacy_metadata_file", "custom_finder",
])
def test_warm_name_cache_keeps_live_provenance_rejections(provider_wheel, monkeypatch, tmp_path, fault):
    import os
    relative = "jittor/probe.py"
    raw = b"actual Host source control\n"
    digest = hashlib.sha256(raw).hexdigest()
    site, info = provider_wheel("jittor", {relative: raw})
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    assert acl_doctor._private_wheel_source("jittor", relative, digest) == site / relative
    other = site / "unrelated-1.dist-info"
    if fault in ("changed_unrelated_name", "same_size_restored_mtime"):
        other.mkdir(); (other / "METADATA").write_text("Name: otherx\nVersion: 1\n")
        acl_doctor._private_wheel_source("jittor", relative, digest)
        before = (other / "METADATA").stat()
        (other / "METADATA").write_text("Name: jittor\nVersion: 1\n")
        if fault == "same_size_restored_mtime":
            os.utime(other / "METADATA", ns=(before.st_atime_ns, before.st_mtime_ns))
            after = (other / "METADATA").stat()
            assert before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
            # BeeGFS may preserve ctime within this same second: content is authoritative.
    elif fault == "duplicate_disguised":
        other.mkdir(); (other / "METADATA").write_text((info / "METADATA").read_text())
    elif fault == "renamed_metadata_directory":
        info.rename(site / "renamed.dist-info")
        other.mkdir(); (other / "METADATA").write_text("Name: jittor\nVersion: 1\n")
    elif fault == "new_root":
        missing = tmp_path / "new-root"; missing.mkdir()
        monkeypatch.setattr(acl_doctor.sysconfig, "get_path", lambda name: str(missing))
    elif fault == "deleted_metadata":
        (info / "METADATA").unlink()
    elif fault == "pkg_info_fallback":
        (info / "METADATA").unlink(); (info / "PKG-INFO").write_text("Name: foreign\nVersion: 2.0.2\n")
    elif fault in ("name", "version"):
        (info / "METADATA").write_text("Name: %s\nVersion: %s\n" % (
            "foreign" if fault == "name" else "jittor", "2.0.3" if fault == "version" else "2.0.2"))
    elif fault == "no_wheel": (info / "WHEEL").unlink()
    elif fault == "record": (info / "RECORD").write_text("")
    elif fault == "source": (site / relative).write_bytes(raw + b"changed")
    elif fault == "source_symlink":
        outside = tmp_path / "outside.py"; outside.write_bytes(raw)
        (site / relative).unlink(); (site / relative).symlink_to(outside)
    elif fault == "metadata_symlink":
        target = tmp_path / "foreign-metadata"; target.write_text("Name: foreign\nVersion: 2.0.2\n")
        (info / "METADATA").unlink(); (info / "METADATA").symlink_to(target)
    elif fault == "legacy_metadata_file":
        (site / "disguised.egg-info").write_text("Name: jittor\nVersion: 2.0.2\n")
    elif fault == "custom_finder":
        outside = tmp_path / "custom.dist-info"; outside.mkdir()
        (outside / "METADATA").write_text("Name: jittor\nVersion: 2.0.2\n")
        class Finder:
            @staticmethod
            def find_distributions(context): return [metadata.PathDistribution(outside)]
        monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, Finder()])
    with pytest.raises((RuntimeError, TypeError)):
        acl_doctor._private_wheel_source("jittor", relative, digest)


@pytest.mark.parametrize("layout", ["dist-info", "egg-info", "upper", "pkg-info", "legacy"])
def test_metadata_directory_and_header_names_match_original_discovery(tmp_path, monkeypatch, layout):
    site = tmp_path / "inventory"; site.mkdir()
    if layout == "legacy":
        (site / "disguised.egg-info").write_text("Name: jittor\nVersion: 2.0.2\n")
    else:
        info = site / ("Disguised.DIST-INFO" if layout == "upper" else "disguised." + ("egg-info" if layout == "egg-info" else "dist-info"))
        info.mkdir()
        (info / ("PKG-INFO" if layout == "pkg-info" else "METADATA")).write_text("Name: JITTOR\nVersion: 2.0.2\n")
    old = [x for x in metadata.distributions(path=[str(site)]) if x.metadata.get("Name", "").lower().replace("_", "-") == "jittor"]
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    assert len(old) == 1
    assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == len(old)
    assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == len(old)


@pytest.mark.parametrize("payload", [
    "Name: JITTOR\nVersion: 2.0.2\n",
    "Name: jittor\nName: foreign\nVersion: 2.0.2\n",
    "Name: jittor\n folded\nVersion: 2.0.2\n",
    "Name: jittor_compat\r\nVersion: 2.0.2\r\n",
    "Version: 2.0.2\n\nName: body-only\n",
    "Name: \nVersion: 2.0.2\n",
])
def test_cached_name_exact_original_header_semantics(tmp_path, monkeypatch, payload):
    site = tmp_path / "headers"; site.mkdir()
    info = site / "arbitrary.dist-info"; info.mkdir()
    (info / "METADATA").write_text(payload)
    original = metadata.PathDistribution(info).metadata.get("Name", "").lower().replace("_", "-")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    assert len(acl_doctor._private_installed_distributions({site}, original)) == 1
    assert len(acl_doctor._private_installed_distributions({site}, original)) == 1


def test_custom_distribution_subclass_metadata_override_is_not_cached(provider_wheel, monkeypatch, tmp_path):
    # Actual stdlib subclass and real metadata files are explicit Host controls.
    relative = "jittor/probe.py"; raw = b"source"
    site, info = provider_wheel("jittor", {relative: raw})
    other = site / "other.dist-info"; other.mkdir()
    (other / "METADATA").write_text("Name: other\nVersion: 2.0.2\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    digest = hashlib.sha256(raw).hexdigest()
    acl_doctor._private_wheel_source("jittor", relative, digest)
    class Override(metadata.PathDistribution):
        @property
        def metadata(self): return metadata.PathDistribution(info).metadata
    class Finder:
        @staticmethod
        def find_distributions(context): return [Override(other)]
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, Finder()])
    with pytest.raises(RuntimeError, match="one installed"):
        acl_doctor._private_wheel_source("jittor", relative, digest)


def test_name_cache_retains_only_current_full_inputs_and_propagates_decode_errors(tmp_path, monkeypatch):
    site = tmp_path / "bounded"; site.mkdir()
    info = site / "arbitrary.dist-info"; info.mkdir()
    source = info / "METADATA"
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_NAMES", {})
    for version in ("1", "2", "3"):
        text = "Name: jittor\nVersion: " + version + "\n"
        source.write_text(text)
        assert len(acl_doctor._private_installed_distributions({site}, "jittor")) == 1
        assert acl_doctor._PRIVATE_WHEEL_NAMES == {text: "jittor"}
    previous = acl_doctor._PRIVATE_WHEEL_NAMES
    source.write_bytes(b"Name: jittor\n\xff")
    with pytest.raises(UnicodeDecodeError):
        acl_doctor._private_installed_distributions({site}, "jittor")
    assert acl_doctor._PRIVATE_WHEEL_NAMES is previous
    source.unlink(); info.rmdir()
    assert acl_doctor._private_installed_distributions({site}, "jittor") == []
    assert not acl_doctor._PRIVATE_WHEEL_NAMES


# These are real stdlib metadata objects over Host control files, not installed
# release, native Tensor, Core or accelerator acceptance.
def test_record_cache_reconstructs_fresh_distribution_owned_entries(provider_wheel, monkeypatch):
    site, info = provider_wheel("jittor", {"jittor/probe.py": b"source"})
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    first = metadata.PathDistribution(info)
    old = acl_doctor._private_wheel_entries(first, "jittor/probe.py")[0]
    old.hash.value = "poisoned"; old.size = -1
    second = metadata.PathDistribution(info)
    current = acl_doctor._private_wheel_entries(second, "jittor/probe.py")[0]
    assert current.dist is second and old.dist is first and current is not old
    expected = [e for e in second.files if str(e) == "jittor/probe.py"][0]
    assert acl_doctor._record_fields(current) == acl_doctor._record_fields(expected)
    assert current.hash is not old.hash


@pytest.mark.parametrize("fault", ["record_hash", "record_size", "record_duplicate", "record_deleted",
    "record_empty", "same_size_restored_mtime", "source", "source_symlink", "wheel_deleted",
    "version", "duplicate_distribution", "wrong_root"])
def test_warm_record_cache_keeps_all_live_source_checks(provider_wheel, monkeypatch, tmp_path, fault):
    import os
    relative = "jittor/probe.py"; raw = b"actual source"
    site, info = provider_wheel("jittor", {relative: raw})
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    assert acl_doctor._private_wheel_source("jittor", relative, digest) == site / relative
    path = info / "RECORD"; text = path.read_text()
    if fault in ("record_hash", "same_size_restored_mtime"):
        before = path.stat()
        changed = text.replace("sha256=", "sha512=")
        path.write_text(changed)
        if fault == "same_size_restored_mtime":
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_size == before.st_size and path.stat().st_mtime_ns == before.st_mtime_ns
    elif fault == "record_size": path.write_text(text.rsplit(",", 1)[0] + ",0\n")
    elif fault == "record_duplicate": path.write_text(text + text)
    elif fault == "record_deleted": path.unlink()
    elif fault == "record_empty": path.write_text("")
    elif fault == "source": (site / relative).write_bytes(raw + b"changed")
    elif fault == "source_symlink":
        outside = tmp_path / "outside.py"; outside.write_bytes(raw)
        (site / relative).unlink(); (site / relative).symlink_to(outside)
    elif fault == "wheel_deleted": (info / "WHEEL").unlink()
    elif fault == "version": (info / "METADATA").write_text("Name: jittor\nVersion: 2.0.3\n")
    elif fault == "duplicate_distribution":
        other = site / "disguised.dist-info"; other.mkdir()
        (other / "METADATA").write_text((info / "METADATA").read_text())
    elif fault == "wrong_root":
        other = tmp_path / "other"; other.mkdir()
        monkeypatch.setattr(acl_doctor.sysconfig, "get_path", lambda name: str(other))
    with pytest.raises(RuntimeError):
        acl_doctor._private_wheel_source("jittor", relative, digest)


@pytest.mark.parametrize("text", [
    "jittor//probe.py,sha256=abc,0002\n",
    '"jittor/probe.py",sha256=abc,2\n',
    "jittor/probe.py,,\n",
    "jittor/probe.py,missing-equals,+2\n",
    "jittor/probe.py,sha256=abc,2\njittor/probe.py,sha256=def,3\n",
    "unrelated.py,,\njittor/probe.py,sha256=abc,2\n",
])
def test_record_cached_rows_exact_original_parser_fields(tmp_path, monkeypatch, text):
    info = tmp_path / "controls.dist-info"; info.mkdir()
    (info / "RECORD").write_text(text)
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    original = metadata.PathDistribution(info)
    expected = [acl_doctor._record_fields(e) for e in original.files if str(e) == "jittor/probe.py"]
    for _ in range(2):
        dist = metadata.PathDistribution(info)
        got = acl_doctor._private_wheel_entries(dist, "jittor/probe.py")
        assert [acl_doctor._record_fields(e) for e in got] == expected
        assert all(e.dist is dist for e in got)


@pytest.mark.parametrize("bad", ["\n", "other.py,sha256=abc,not-an-int\n", "other.py,a,1,extra\n"])
def test_record_all_row_errors_match_original_and_do_not_publish_cache(tmp_path, monkeypatch, bad):
    info = tmp_path / "controls.dist-info"; info.mkdir()
    path = info / "RECORD"; path.write_text("jittor/probe.py,sha256=abc,2\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    dist = metadata.PathDistribution(info)
    acl_doctor._private_wheel_entries(dist, "jittor/probe.py")
    previous = acl_doctor._PRIVATE_WHEEL_RECORD
    path.write_text(path.read_text() + bad)
    with pytest.raises(Exception) as original:
        _ = metadata.PathDistribution(info).files
    with pytest.raises(type(original.value)):
        acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
    assert acl_doctor._PRIVATE_WHEEL_RECORD is previous


def test_record_subclass_and_instance_override_keep_original_files_parser(tmp_path, monkeypatch):
    info = tmp_path / "controls.dist-info"; info.mkdir()
    (info / "RECORD").write_text("jittor/probe.py,sha256=abc,2\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
    class Override(metadata.PathDistribution):
        @property
        def files(self): raise ValueError("original custom files error")
    with pytest.raises(ValueError, match="original custom"):
        acl_doctor._private_wheel_entries(Override(info), "jittor/probe.py")
    dist = metadata.PathDistribution(info)
    def original_override(): raise ValueError("original instance files error")
    dist._read_files_distinfo = original_override
    with pytest.raises(ValueError, match="original instance"):
        acl_doctor._private_wheel_entries(dist, "jittor/probe.py")


def test_record_cache_has_only_one_latest_input_and_propagates_decode_error(tmp_path, monkeypatch):
    info = tmp_path / "controls.dist-info"; info.mkdir()
    path = info / "RECORD"
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    for value in ("abc", "def", "ghi"):
        text = "jittor/probe.py,sha256=" + value + ",2\n"; path.write_text(text)
        acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
        assert acl_doctor._PRIVATE_WHEEL_RECORD[0] == text
        assert len(acl_doctor._PRIVATE_WHEEL_RECORD[1]) == 1
    previous = acl_doctor._PRIVATE_WHEEL_RECORD
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
    assert acl_doctor._PRIVATE_WHEEL_RECORD is previous


def test_warm_record_cache_preserves_csv_field_limit_errors(tmp_path, monkeypatch):
    import csv
    info = tmp_path / "controls.dist-info"; info.mkdir()
    (info / "RECORD").write_text("jittor/probe.py,sha256=abc,2\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
    before = csv.field_size_limit()
    try:
        csv.field_size_limit(4)
        with pytest.raises(csv.Error): _ = metadata.PathDistribution(info).files
        with pytest.raises(csv.Error):
            acl_doctor._private_wheel_entries(metadata.PathDistribution(info), "jittor/probe.py")
    finally:
        csv.field_size_limit(before)


@pytest.mark.parametrize("change", ["files_property", "distinfo_function", "files_live_code"])
def test_warm_record_cache_keeps_public_parser_replacements(tmp_path, monkeypatch, change):
    # Actual stdlib descriptors/functions over real Host control files. No
    # model, Runtime, installed release or device is substituted here.
    info = tmp_path / "controls.dist-info"; info.mkdir()
    (info / "RECORD").write_text("jittor/probe.py,sha256=abc,2\n")
    monkeypatch.setattr(acl_doctor, "_PRIVATE_WHEEL_RECORD", None)
    dist = metadata.PathDistribution(info)
    acl_doctor._private_wheel_entries(dist, "jittor/probe.py")
    previous = acl_doctor._PRIVATE_WHEEL_RECORD
    def changed(self):
        raise ValueError("public parser changed")
    if change == "files_property":
        monkeypatch.setattr(metadata.Distribution, "files", property(changed))
    elif change == "distinfo_function":
        monkeypatch.setattr(metadata.Distribution, "_read_files_distinfo", changed)
    else:
        monkeypatch.setattr(metadata.Distribution.files.fget, "__code__", changed.__code__)
    with pytest.raises(ValueError, match="public parser changed"):
        _ = dist.files
    with pytest.raises(ValueError, match="public parser changed"):
        acl_doctor._private_wheel_entries(dist, "jittor/probe.py")
    assert acl_doctor._PRIVATE_WHEEL_RECORD is previous


@pytest.mark.parametrize("layout", ["dist-info", "legacy-egg-info"])
def test_directory_inventory_refreshes_with_restored_timestamp(provider_wheel, layout):
    """A newly added conflicting release cannot hide in the stdlib directory cache."""
    import os
    relative = "jittor/probe.py"
    raw = b"actual source"
    site, info = provider_wheel("jittor", {relative: raw})
    metadata.MetadataPathFinder.invalidate_caches()
    digest = hashlib.sha256(raw).hexdigest()
    assert acl_doctor._private_wheel_source("jittor", relative, digest) == site / relative
    before = site.stat()
    if layout == "dist-info":
        other = site / "hidden.dist-info"
        other.mkdir()
        (other / "METADATA").write_bytes((info / "METADATA").read_bytes())
    else:
        (site / "hidden.egg-info").write_bytes((info / "METADATA").read_bytes())
    os.utime(site, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert site.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(RuntimeError, match="one installed"):
        acl_doctor._private_wheel_source("jittor", relative, digest)
