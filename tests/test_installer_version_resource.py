"""Tests for the Windows version resource and Authenticode signing wiring.

The installer exe shipped with a COMPLETELY EMPTY version block until
`build_installer.write_version_file` existed: PyInstaller emits no
FileDescription/FileVersion/ProductName at all unless a version file is passed to
`EXE(version=...)`. Combined with mark-of-the-web on a download, that is the worst
reputation profile a 140 MB unsigned binary can present to SmartScreen.

None of this is observable from CI's Linux build, so these tests assert the
generated artifacts directly rather than the built exe.
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import pytest
import yaml

import install.build_installer as bi

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "build-installer.yml"


# ---------------------------------------------------------------------------
# parse_version_tuple
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2.32.0", (2, 32, 0, 0)),
        ("2.32", (2, 32, 0, 0)),
        ("1", (1, 0, 0, 0)),
        ("2.32.0.4", (2, 32, 0, 4)),
        # PEP 440 suffixes have nowhere to go in a VS_FIXEDFILEINFO.
        ("2.32.0rc1", (2, 32, 0, 0)),
        ("2.32.0.dev5", (2, 32, 0, 0)),
        ("2.32.0+local", (2, 32, 0, 0)),
        # More than four components: keep the leading four.
        ("1.2.3.4.5", (1, 2, 3, 4)),
        # A leading "v" or a PEP 440 epoch must not be read as a release component.
        ("v2.32.0", (2, 32, 0, 0)),
        ("1!2.32.0", (2, 32, 0, 0)),
        ("v1!2.32.0rc1", (2, 32, 0, 0)),
    ],
)
def test_parse_version_tuple_normalizes_pep440_versions_to_four_ints(version, expected):
    """Test that parse_version_tuple pads, truncates and drops PEP 440 suffixes."""
    assert bi.parse_version_tuple(version) == expected


@pytest.mark.unit
def test_parse_version_tuple_clamps_a_field_wider_than_16_bits():
    """Test that parse_version_tuple clamps when a component exceeds 0xFFFF.

    The resource compiler silently truncates a wider field, which would ship an exe
    reporting a version that is not the one built.
    """
    assert bi.parse_version_tuple("70000.1.2.3") == (0xFFFF, 1, 2, 3)


@pytest.mark.unit
def test_parse_version_tuple_returns_zeros_when_no_leading_number():
    """Test that parse_version_tuple degrades to zeros rather than raising."""
    assert bi.parse_version_tuple("not-a-version") == (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# render_version_resource
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_render_version_resource_populates_every_field_smartscreen_reads():
    """Test that render_version_resource emits the strings Explorer shows."""
    text = bi.render_version_resource("2.32.0", "BFS2-v2.32.0-Installer.exe", years="2025-2026")
    for field in (
        "CompanyName",
        "FileDescription",
        "FileVersion",
        "InternalName",
        "LegalCopyright",
        "OriginalFilename",
        "ProductName",
        "ProductVersion",
    ):
        assert f"StringStruct('{field}'" in text, f"{field} missing from version resource"
    assert bi.COMPANY_NAME in text
    assert bi.PRODUCT_NAME in text
    assert bi.FILE_DESCRIPTION in text
    assert "BFS2-v2.32.0-Installer.exe" in text
    assert "filevers=(2, 32, 0, 0)" in text
    assert "Copyright (c) 2025-2026" in text
    assert bi.COPYRIGHT_AUTHOR in text


@pytest.mark.unit
def test_render_version_resource_declares_the_langid_it_uses():
    """Test that the StringTable langid is also declared in VarFileInfo.

    Explorer ignores a StringTable whose language is not listed in the Translation
    VarStruct, which is the usual way a populated version block still reads blank.
    040904B0 is US English / Unicode, i.e. [1033, 1200].
    """
    text = bi.render_version_resource("2.32.0", "x.exe", years="2025-2026")
    assert "'040904B0'" in text
    assert "VarStruct('Translation', [1033, 1200])" in text


@pytest.mark.unit
def test_render_version_resource_parses_with_pyinstallers_own_parser(tmp_path, monkeypatch):
    """Test that the generated text is accepted by PyInstaller's version parser.

    Asserting on our own string is not enough: PyInstaller evaluates this file, so a
    grammar slip would only surface as a Windows-only build failure at release time.
    """
    pytest.importorskip("PyInstaller")
    pytest.importorskip("pefile")
    import PyInstaller.compat as pyi_compat

    # versioninfo imports win32api at module scope purely to READ resources out of a
    # real PE; the text parser below never touches it, so stub it in to make the
    # module importable off Windows.
    monkeypatch.setattr(pyi_compat, "win32api", types.SimpleNamespace(), raising=False)
    monkeypatch.setitem(sys.modules, "pywintypes", types.ModuleType("pywintypes"))
    from PyInstaller.utils.win32 import versioninfo

    path = tmp_path / "version.txt"
    path.write_text(
        bi.render_version_resource("2.32.0", "BFS2-v2.32.0-Installer.exe", years="2025-2026"),
        encoding="utf-8",
    )
    info = versioninfo.load_version_info_from_text_file(str(path))
    rendered = str(info)
    assert "FileDescription" in rendered
    assert "ProductName" in rendered


# ---------------------------------------------------------------------------
# write_version_file / build_spec wiring
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_write_version_file_writes_utf8_next_to_the_spec(tmp_path):
    """Test that write_version_file returns a readable path in the build dir."""
    path = bi.write_version_file("2.32.0", "BFS2-v2.32.0-Installer.exe", tmp_path)
    assert path.parent == tmp_path
    assert "VSVersionInfo" in path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_build_spec_passes_a_version_file_to_exe_on_windows(monkeypatch, tmp_path):
    """Test that the Windows spec sets EXE(version=...) and disables UPX.

    Without `version=`, PyInstaller ships an empty version block. UPX packing is a
    first-order Defender heuristic and invalidates the PE checksum Authenticode
    writes, so it must stay off.
    """
    monkeypatch.setattr(bi, "IS_WINDOWS", True)
    monkeypatch.setattr(bi, "REPO_ROOT", tmp_path)
    spec = bi.build_spec(bundle_source=False, version="2.32.0", patched_source="# stub\n")
    text = spec.read_text(encoding="utf-8")
    assert "version=r'" in text
    assert "upx=False" in text
    assert "upx=True" not in text
    version_file = Path(text.split("version=r'")[1].split("'")[0])
    assert version_file.exists()
    assert "StringStruct('ProductName'" in version_file.read_text(encoding="utf-8")


@pytest.mark.unit
def test_build_spec_omits_the_version_file_on_linux(monkeypatch, tmp_path):
    """Test that no version resource is emitted for the ELF build.

    A version resource is a Windows PE concept; PyInstaller ignores `version=`
    elsewhere, so emitting one would be dead weight in the spec.
    """
    monkeypatch.setattr(bi, "IS_WINDOWS", False)
    monkeypatch.setattr(bi, "REPO_ROOT", tmp_path)
    spec = bi.build_spec(bundle_source=False, version="2.32.0", patched_source="# stub\n")
    assert "version=r'" not in spec.read_text(encoding="utf-8")


@pytest.mark.unit
def test_build_spec_writes_utf8_that_pyinstaller_can_compile(monkeypatch, tmp_path):
    """Test that the generated spec and patched source survive PyInstaller's loader.

    PyInstaller reads both with `compile(f.read(), ...)` on raw bytes, which PEP 263
    decodes as UTF-8. Writing them with the platform default encoding is therefore a
    Windows-only build break: the spec template carries an em dash, and
    bfs2_installer.py carries 149 non-ASCII runs including arrows that cp1252 cannot
    encode at all -- so a cp1252 runner either writes a file PyInstaller cannot parse
    or raises UnicodeEncodeError outright.
    """
    monkeypatch.setattr(bi, "IS_WINDOWS", True)
    monkeypatch.setattr(bi, "REPO_ROOT", tmp_path)
    # Round-trip a non-ASCII payload of each kind the real installer source uses.
    patched = "# arrow -> \u2192 and em dash \u2014\nX = 1\n"
    spec = bi.build_spec(bundle_source=False, version="2.32.0", patched_source=patched)

    for path in (spec, spec.parent / "bfs2_installer.py"):
        raw = path.read_bytes()
        raw.decode("utf-8")  # raises if the file was written in another codec
        compile(raw, str(path), "exec")  # exactly what PyInstaller does

    assert "\u2192" in (spec.parent / "bfs2_installer.py").read_text(encoding="utf-8")


@pytest.mark.unit
def test_build_installer_never_relies_on_the_platform_default_encoding():
    """Test that no read_text/write_text in build_installer.py omits encoding=.

    The default is UTF-8 on Linux and the ANSI codepage on Windows, so an omission
    here is invisible to Test (Linux) and to every local run off Windows.
    """
    source = (Path(bi.__file__)).read_text(encoding="utf-8")
    bare = re.findall(r"\.(?:read_text|write_text)\(((?:[^()]|\([^()]*\))*)\)", source)
    offenders = [call for call in bare if "encoding=" not in call]
    assert not offenders, f"file I/O without an explicit encoding: {offenders}"


# ---------------------------------------------------------------------------
# Signing workflow wiring
# ---------------------------------------------------------------------------


def _build_steps() -> list[dict]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["build"]["steps"]


def _step(name: str) -> dict:
    for step in _build_steps():
        if step.get("name") == name:
            return step
    raise AssertionError(f"step {name!r} not found in build-installer.yml")


@pytest.mark.unit
def test_signing_is_optional_so_an_unprovisioned_repo_still_builds():
    """Test that every signing secret is declared optional on workflow_call.

    A required secret would break the release pipeline for anyone without a
    certificate, which is every fork and this repo until one is provisioned.
    """
    # PyYAML parses the bare `on:` key as the boolean True.
    triggers = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]
    secrets = triggers["workflow_call"]["secrets"]
    assert set(secrets) == {
        "WINDOWS_SIGNING_PFX_BASE64",
        "WINDOWS_SIGNING_PFX_PASSWORD",
        "AZURE_SIGNING_TENANT_ID",
        "AZURE_SIGNING_CLIENT_ID",
        "AZURE_SIGNING_CLIENT_SECRET",
    }
    for name, spec in secrets.items():
        assert spec.get("required") is False, f"{name} must stay optional"


@pytest.mark.unit
def test_signing_method_is_resolved_in_a_run_step_not_an_if_expression():
    """Test that the backend is selected via a step output.

    Secrets are not readable inside an `if:` expression on a called workflow, so
    gating the signing steps directly on `secrets.X != ''` silently never fires.
    """
    detect = _step("Determine code-signing method")
    assert detect["id"] == "signing"
    assert "WINDOWS_SIGNING_PFX_BASE64" in yaml.dump(detect["env"])
    assert "AZURE_SIGNING_CLIENT_ID" in yaml.dump(detect["env"])
    for method in ("pfx", "azure", "none"):
        assert f"method={method}" in detect["run"]

    for step_name, method in [
        ("Sign installer (PFX certificate)", "pfx"),
        ("Sign installer (Azure Artifact Signing)", "azure"),
    ]:
        cond = _step(step_name)["if"]
        assert "runner.os == 'Windows'" in cond
        assert f"steps.signing.outputs.method == '{method}'" in cond


@pytest.mark.unit
def test_both_signing_backends_countersign_with_an_rfc3161_timestamp():
    """Test that signatures are timestamped so they outlive the certificate.

    Without a countersignature every previously shipped installer starts failing
    verification the day the certificate expires.
    """
    assert "/tr http://timestamp.digicert.com" in _step("Sign installer (PFX certificate)")["run"]
    azure = _step("Sign installer (Azure Artifact Signing)")["with"]
    assert azure["timestamp-rfc3161"].startswith("http")


@pytest.mark.unit
def test_pfx_is_written_outside_the_workspace_and_always_deleted():
    """Test that the decoded PFX cannot leak into an uploaded artifact.

    The upload step globs `dist/`, but a private key left anywhere in the workspace
    is one mis-scoped path away from being published on a release.
    """
    run = _step("Sign installer (PFX certificate)")["run"]
    assert "RUNNER_TEMP" in run
    assert "finally" in run
    assert "Remove-Item $pfx -Force" in run


@pytest.mark.unit
def test_build_fails_when_signing_was_attempted_but_produced_no_valid_signature():
    """Test that a failed signing run cannot ship as a silently unsigned build."""
    run = _step("Verify Authenticode signature")["run"]
    assert "Get-AuthenticodeSignature" in run
    assert "-ne 'Valid'" in run
    assert "throw" in run


@pytest.mark.unit
def test_build_fails_when_the_version_resource_did_not_land():
    """Test that CI asserts the version block rather than trusting the build log.

    The version file is generated by build_installer.py on the Windows runner only,
    so nothing else in the repo can observe whether it was applied.
    """
    run = _step("Verify Authenticode signature")["run"]
    for field in ("FileDescription", "ProductName", "FileVersion"):
        assert field in run
    assert "IsNullOrWhiteSpace" in run


@pytest.mark.unit
def test_signing_runs_before_the_artifact_is_uploaded():
    """Test step ordering: an artifact uploaded before signing ships unsigned."""
    names = [s.get("name") for s in _build_steps()]
    assert names.index("Sign installer (PFX certificate)") < names.index("Upload artifact")
    assert names.index("Sign installer (Azure Artifact Signing)") < names.index("Upload artifact")
    assert names.index("Verify Authenticode signature") < names.index("Upload artifact")


@pytest.mark.unit
def test_release_please_forwards_only_the_signing_secrets_to_the_called_workflow():
    """Test that the release path can sign, without handing over every secret.

    A reusable workflow receives no secrets unless the caller passes them, so
    releases would ship unsigned while manual dispatches signed fine. But
    `secrets: inherit` does NOT filter by the callee's `secrets:` block -- it passes
    every repository secret, which would run the installer build (it pip-installs
    PyInstaller and freezes third-party wheels) with the org-scoped PATs in its
    environment for no signing benefit at all.
    """
    caller = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "release-please.yml"
    job = yaml.safe_load(caller.read_text(encoding="utf-8"))["jobs"]["build-installers"]
    assert job["secrets"] != "inherit", "name the signing secrets explicitly; inherit passes all of them"
    assert set(job["secrets"]) == {
        "WINDOWS_SIGNING_PFX_BASE64",
        "WINDOWS_SIGNING_PFX_PASSWORD",
        "AZURE_SIGNING_TENANT_ID",
        "AZURE_SIGNING_CLIENT_ID",
        "AZURE_SIGNING_CLIENT_SECRET",
    }


@pytest.mark.unit
def test_no_reusable_workflow_call_inherits_every_secret():
    """Test that no caller reaches for `secrets: inherit`.

    It is the one-word form of handing a build job every PAT in the repository.
    """
    workflow_dir = Path(__file__).resolve().parent.parent / ".github" / "workflows"
    # GitHub Actions accepts both extensions, so globbing one lets a .yaml workflow
    # slip past the guard.
    workflows = sorted([*workflow_dir.glob("*.yml"), *workflow_dir.glob("*.yaml")])
    assert workflows, "no workflows found -- the guard would pass vacuously"
    offenders = []
    for path in workflows:
        for job_name, job in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("jobs", {}).items():
            if isinstance(job, dict) and job.get("secrets") == "inherit":
                offenders.append(f"{path.name}:{job_name}")
    assert not offenders, f"`secrets: inherit` passes every repository secret: {offenders}"


@pytest.mark.unit
def test_both_backends_describe_the_product_the_same_way():
    """Test that the UAC prompt reads the same whichever backend signed the build."""
    pfx = _step("Sign installer (PFX certificate)")["run"]
    azure = _step("Sign installer (Azure Artifact Signing)")["with"]
    assert '/d "BFS2 Installer"' in pfx
    assert azure["description"] == "BFS2 Installer"
    assert azure["description-url"] == "https://github.com/AllenCell/biofile-segmentation"


@pytest.mark.unit
def test_copyright_year_is_pinned_not_read_from_the_clock():
    """Test that rebuilding an old tag reproduces the same version resource.

    Re-dispatching build-installer.yml for an already-released tag is a supported
    recovery path; a build-time year would silently make the rebuild differ from the
    asset already on the release.
    """
    assert bi.COPYRIGHT_YEARS == "2025-2026"
    assert f"Copyright (c) {bi.COPYRIGHT_YEARS}" in bi.render_version_resource("2.32.0", "x.exe")
    # The exe's copyright line must not drift from LICENSE.
    license_text = (Path(bi.REPO_ROOT) / "LICENSE").read_text(encoding="utf-8")
    assert f"Copyright (c) {bi.COPYRIGHT_YEARS}, {bi.COPYRIGHT_HOLDER}" in license_text


@pytest.mark.unit
def test_pfx_step_names_the_likely_cause_when_the_password_is_missing():
    """Test that a half-provisioned repo fails diagnosably.

    With the base64 secret set and the password unset, signtool's own failure is an
    opaque exit code on a release build.
    """
    run = _step("Sign installer (PFX certificate)")["run"]
    assert "WINDOWS_SIGNING_PFX_PASSWORD is empty" in run
    assert "WINDOWS_SIGNING_PFX_PASSWORD matches it" in run


# ---------------------------------------------------------------------------
# Branding: icon, splash, console hiding
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_build_spec_brands_the_windows_exe(monkeypatch, tmp_path):
    """Test that the Windows spec sets an icon, a splash and hides the owned console.

    The default PyInstaller icon and a black console window behind the GUI both
    read as an untrusted tool; the splash covers the silent one-file unpack.
    """
    monkeypatch.setattr(bi, "IS_WINDOWS", True)
    monkeypatch.setattr(bi, "REPO_ROOT", tmp_path)
    text = bi.build_spec(bundle_source=False, version="2.32.0", patched_source="# stub\n").read_text(encoding="utf-8")
    compile(text, "bfs2_installer.spec", "exec")
    assert "icon=r'" in text and "bfs2.ico'" in text
    assert "hide_console='hide-early'" in text
    assert "splash = Splash(" in text
    # The shortcuts need the .ico at install time, not just baked into the exe.
    assert "bfs2.ico', 'brand')" in text
    # The splash must be in the EXE's TOC or the bootloader never shows it.
    assert "a.scripts,\n    splash,\n    splash.binaries," in text
    # console=True stays: the README documents `BFS2-Installer.exe --no-gui`
    # from a terminal, which a windowed exe could not print to.
    assert "console=True" in text


@pytest.mark.unit
def test_build_spec_leaves_the_linux_exe_unbranded_but_bundles_the_logo(monkeypatch, tmp_path):
    """Test that the Windows-only options stay out of the ELF spec, while the GUI logo ships."""
    monkeypatch.setattr(bi, "IS_WINDOWS", False)
    monkeypatch.setattr(bi, "REPO_ROOT", tmp_path)
    text = bi.build_spec(bundle_source=False, version="2.32.0", patched_source="# stub\n").read_text(encoding="utf-8")
    assert "Splash(" not in text
    assert "hide_console" not in text
    assert "icon=r'" not in text
    assert "bfs2_logo_64.png" in text and "'brand'" in text


@pytest.mark.unit
def test_brand_assets_are_committed():
    """Test that every asset the spec references exists, so the build cannot miss one."""
    for name in ("bfs2.ico", "bfs2_logo_64.png", "splash.png"):
        path = bi.BRAND_DIR / name
        assert path.is_file() and path.stat().st_size > 0, name
    # An .ico is a directory of images; 16 and 256 cover the title bar and Explorer.
    ico = (bi.BRAND_DIR / "bfs2.ico").read_bytes()
    assert ico[:4] == b"\x00\x00\x01\x00"
    count = int.from_bytes(ico[4:6], "little")
    widths = {ico[6 + 16 * i] for i in range(count)}
    assert {16, 0} <= widths  # width byte 0 means 256
