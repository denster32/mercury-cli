use std::fs;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::{symlink, PermissionsExt};
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::process::{Command, Output};

fn section_between<'a>(content: &'a str, start_marker: &str, end_marker: Option<&str>) -> &'a str {
    let start = content
        .find(start_marker)
        .unwrap_or_else(|| panic!("expected marker `{start_marker}` in workflow"));
    let rest = &content[start..];
    match end_marker {
        Some(end) => {
            let end_idx = rest
                .find(end)
                .unwrap_or_else(|| panic!("expected end marker `{end}` in workflow"));
            &rest[..end_idx]
        }
        None => rest,
    }
}

#[test]
fn release_workflow_scopes_permissions_and_attests_build_provenance() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = fs::read_to_string(repo_root.join(".github/workflows/release.yml"))
        .expect("release workflow should exist")
        .replace("\r\n", "\n");

    let top_level = section_between(&workflow, "permissions:", Some("\njobs:"));
    assert!(
        top_level.contains("contents: read"),
        "top-level permissions should grant `contents: read`"
    );
    assert!(
        !top_level.contains("contents: write"),
        "top-level permissions must not grant `contents: write`"
    );
    assert!(
        !top_level.contains("id-token: write"),
        "top-level permissions must not grant `id-token: write`"
    );
    assert!(
        !top_level.contains("attestations: write"),
        "top-level permissions must not grant `attestations: write`"
    );

    let tier1_job = section_between(
        &workflow,
        "  tier1-release-gate:",
        Some("\n  build-and-release:"),
    );
    assert!(
        !tier1_job.contains("permissions:"),
        "tier1-release-gate should inherit read-only top-level permissions"
    );

    let build_job = section_between(&workflow, "  build-and-release:", None);
    let build_permissions = section_between(build_job, "    permissions:", Some("\n    runs-on:"));
    for expected_perm in ["contents: write", "id-token: write", "attestations: write"] {
        assert!(
            build_permissions.contains(expected_perm),
            "build-and-release job permissions should contain `{expected_perm}`"
        );
    }

    let package_idx = build_job
        .find("id: package")
        .expect("package step should exist");
    let benchmark_idx = build_job
        .find("id: benchmark_bundle")
        .expect("benchmark_bundle step should exist");
    let publish_idx = build_job
        .find("uses: softprops/action-gh-release@v2")
        .expect("release publish step should exist");

    let archive_attest_block = "\
      - name: Attest release archive provenance
        uses: actions/attest-build-provenance@v2
        with:
          subject-path: ${{ steps.package.outputs.archive }}";
    let archive_attest_idx = build_job
        .find(archive_attest_block)
        .expect("release archive provenance attestation step should exist");

    let benchmark_attest_block = "\
      - name: Attest benchmark bundle provenance
        if: steps.benchmark_bundle.outputs.archive != ''
        uses: actions/attest-build-provenance@v2
        with:
          subject-path: ${{ steps.benchmark_bundle.outputs.archive }}";
    let benchmark_attest_idx = build_job
        .find(benchmark_attest_block)
        .expect("benchmark bundle provenance attestation step should exist");

    assert!(
        archive_attest_idx > package_idx && archive_attest_idx < publish_idx,
        "release archive attestation must run after packaging and before publishing"
    );
    assert!(
        benchmark_attest_idx > benchmark_idx && benchmark_attest_idx < publish_idx,
        "benchmark bundle attestation must run after benchmark packaging and before publishing"
    );
}

#[test]
fn docs_document_sha256_and_provenance_verification() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let readme = fs::read_to_string(repo_root.join("README.md")).expect("README.md should exist");
    let security =
        fs::read_to_string(repo_root.join("SECURITY.md")).expect("SECURITY.md should exist");

    for (name, doc) in [("README.md", &readme), ("SECURITY.md", &security)] {
        for expected in [".sha256", "--verify-provenance", "gh attestation verify"] {
            assert!(
                doc.contains(expected),
                "{name} should document `{expected}`"
            );
        }
    }
}

#[cfg(unix)]
mod unix_installer_tests {
    use super::*;

    struct InstallerFixture {
        _temp: tempfile::TempDir,
        fixture_dir: PathBuf,
        mock_bin_dir: PathBuf,
        bin_dir: PathBuf,
        archive_name: String,
        archive_path: PathBuf,
        checksum_path: PathBuf,
        valid_sha256: String,
    }

    fn write_executable(path: &Path, contents: &str) {
        fs::write(path, contents).expect("should write executable script");
        let mut perms = fs::metadata(path)
            .expect("should read metadata")
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).expect("should chmod executable");
    }

    fn host_archive_target_or_shim(mock_bin_dir: &Path) -> &'static str {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            "aarch64-apple-darwin"
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            "x86_64-unknown-linux-gnu"
        } else {
            write_executable(
                &mock_bin_dir.join("uname"),
                "#!/usr/bin/env bash\nif [[ \"$1\" == \"-s\" ]]; then echo Linux; else echo x86_64; fi\n",
            );
            "x86_64-unknown-linux-gnu"
        }
    }

    fn create_fixture() -> InstallerFixture {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let fixture_dir = temp.path().join("fixtures");
        let mock_bin_dir = temp.path().join("mock-bin");
        let bin_dir = temp.path().join("install-bin");
        fs::create_dir_all(&fixture_dir).expect("should create fixture_dir");
        fs::create_dir_all(&mock_bin_dir).expect("should create mock_bin_dir");

        let archive_target = host_archive_target_or_shim(&mock_bin_dir);
        let version = "1.2.3";
        let package_root = format!("mercury-{version}-{archive_target}");
        let archive_name = format!("{package_root}.tar.gz");

        let staging_dir = temp.path().join("staging");
        let pkg_dir = staging_dir.join(&package_root);
        fs::create_dir_all(&pkg_dir).expect("should create staging package dir");
        write_executable(
            &pkg_dir.join("mercury-cli"),
            "#!/usr/bin/env bash\necho mercury-fixture-ok\n",
        );

        let archive_path = fixture_dir.join(&archive_name);
        let tar_status = Command::new("tar")
            .args([
                "-czf",
                archive_path.to_str().expect("utf-8 path"),
                "-C",
                staging_dir.to_str().expect("utf-8 path"),
                &package_root,
            ])
            .status()
            .expect("tar should run");
        assert!(tar_status.success(), "tar should create fixture archive");

        let sha_output = Command::new("python3")
            .args([
                "-c",
                "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())",
                archive_path.to_str().expect("utf-8 path"),
            ])
            .output()
            .expect("python3 should compute sha256");
        assert!(sha_output.status.success(), "python3 sha256 should succeed");
        let valid_sha256 = String::from_utf8(sha_output.stdout)
            .expect("utf-8 hex")
            .trim()
            .to_string();

        let checksum_path = fixture_dir.join(format!("{archive_name}.sha256"));
        fs::write(&checksum_path, format!("{valid_sha256}  {archive_name}\n"))
            .expect("should write .sha256 fixture");

        let mock_curl = format!(
            r#"#!/usr/bin/env bash
set -euo pipefail
output=""
url=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output|-o)
      output="$2"
      shift 2
      ;;
    --fail|--location|--silent|--show-error|-f|-L|-s|-S)
      shift
      ;;
    *)
      url="$1"
      shift
      ;;
  esac
done
asset_name="$(basename "$url")"
source_file="{fixture_dir}/$asset_name"
if [[ ! -f "$source_file" ]]; then
  echo "curl: (22) The requested URL returned error: 404 ($asset_name)" >&2
  exit 22
fi
cp "$source_file" "$output"
"#,
            fixture_dir = fixture_dir.display()
        );
        write_executable(&mock_bin_dir.join("curl"), &mock_curl);

        InstallerFixture {
            _temp: temp,
            fixture_dir,
            mock_bin_dir,
            bin_dir,
            archive_name,
            archive_path,
            checksum_path,
            valid_sha256,
        }
    }

    fn run_installer(
        fixture: &InstallerFixture,
        extra_args: &[&str],
        custom_path: Option<&str>,
    ) -> Output {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let script = repo_root.join("scripts/install.sh");
        let inherited_path = std::env::var("PATH").unwrap_or_default();
        let path_env = match custom_path {
            Some(p) => p.to_string(),
            None => format!("{}:{inherited_path}", fixture.mock_bin_dir.display()),
        };

        let mut cmd = Command::new("bash");
        cmd.arg(&script)
            .args([
                "--version",
                "v1.2.3",
                "--repo",
                "denster32/mercury-cli",
                "--bin-dir",
                fixture.bin_dir.to_str().expect("utf-8 bin_dir"),
            ])
            .args(extra_args)
            .env("PATH", path_env);
        cmd.output().expect("bash should execute install.sh")
    }

    fn find_in_path(binary: &str) -> Option<PathBuf> {
        let path_var = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(binary);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    #[test]
    fn install_script_verifies_valid_sha256_and_installs_binary_and_symlink() {
        let fixture = create_fixture();
        let output = run_installer(&fixture, &[], None);
        assert!(
            output.status.success(),
            "installer should succeed with valid checksum; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let installed_bin = fixture.bin_dir.join("mercury-cli");
        let compat_link = fixture.bin_dir.join("mercury");
        assert!(installed_bin.is_file(), "mercury-cli should be installed");
        assert_eq!(
            fs::read_link(&compat_link).expect("mercury symlink should exist"),
            PathBuf::from("mercury-cli")
        );

        let bin_output = Command::new(&installed_bin)
            .output()
            .expect("installed mercury-cli should be executable");
        assert!(bin_output.status.success());
        assert_eq!(
            String::from_utf8_lossy(&bin_output.stdout).trim(),
            "mercury-fixture-ok"
        );
    }

    #[test]
    fn install_script_rejects_tampered_archive_before_extraction() {
        let fixture = create_fixture();
        fs::create_dir_all(&fixture.bin_dir).expect("should create bin_dir");
        let sentinel = fixture.bin_dir.join("existing-sentinel");
        fs::write(&sentinel, "keep-me").expect("should write sentinel");

        let mut bytes = fs::read(&fixture.archive_path).expect("should read archive");
        bytes.push(0x00);
        fs::write(&fixture.archive_path, bytes).expect("should tamper archive");

        let output = run_installer(&fixture, &[], None);
        assert!(
            !output.status.success(),
            "installer must fail on tampered archive"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("SHA-256 checksum mismatch"),
            "stderr should explain checksum mismatch, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.join("mercury-cli").exists(),
            "mercury-cli must not be installed on checksum mismatch"
        );
        assert_eq!(
            fs::read_to_string(&sentinel).expect("sentinel should remain untouched"),
            "keep-me"
        );
    }

    #[test]
    fn install_script_rejects_mismatched_filename_in_sha256() {
        let fixture = create_fixture();
        fs::write(
            &fixture.checksum_path,
            format!(
                "{}  mercury-1.2.3-wrong-target.tar.gz\n",
                fixture.valid_sha256
            ),
        )
        .expect("should overwrite checksum with wrong filename");

        let output = run_installer(&fixture, &[], None);
        assert!(
            !output.status.success(),
            "installer must fail when checksum filename does not match archive"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("filename mismatch"),
            "stderr should explain filename mismatch, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.exists(),
            "bin-dir must not be created or modified on filename mismatch"
        );
    }

    #[test]
    fn install_script_rejects_malformed_sha256_file() {
        let fixture = create_fixture();
        fs::write(&fixture.checksum_path, "not-a-valid-sha256-line\n")
            .expect("should overwrite checksum with malformed text");

        let output = run_installer(&fixture, &[], None);
        assert!(
            !output.status.success(),
            "installer must fail on malformed .sha256 file"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("invalid SHA-256 checksum format"),
            "stderr should explain invalid format, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.exists(),
            "bin-dir must not be created or modified on malformed checksum"
        );
    }

    #[test]
    fn install_script_rejects_missing_sha256_file() {
        let fixture = create_fixture();
        fs::remove_file(&fixture.checksum_path).expect("should remove .sha256 file");

        let output = run_installer(&fixture, &[], None);
        assert!(
            !output.status.success(),
            "installer must fail when .sha256 asset is missing"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("failed to download release checksum"),
            "stderr should explain checksum download failure, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.exists(),
            "bin-dir must not be created or modified when .sha256 is missing"
        );
    }

    #[test]
    fn install_script_verify_provenance_succeeds_with_gh() {
        let fixture = create_fixture();
        let gh_log = fixture.fixture_dir.join("gh-args.txt");
        let mock_gh = format!(
            "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"{}\"\nexit 0\n",
            gh_log.display()
        );
        write_executable(&fixture.mock_bin_dir.join("gh"), &mock_gh);

        let output = run_installer(&fixture, &["--verify-provenance"], None);
        assert!(
            output.status.success(),
            "installer should succeed when gh attestation verify passes; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fixture.bin_dir.join("mercury-cli").is_file(),
            "mercury-cli should be installed after provenance verification"
        );

        let logged_args: Vec<String> = fs::read_to_string(&gh_log)
            .expect("gh mock should record arguments")
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert_eq!(logged_args.len(), 5, "unexpected gh args: {logged_args:?}");
        assert_eq!(logged_args[0], "attestation");
        assert_eq!(logged_args[1], "verify");
        assert!(
            logged_args[2].ends_with(&fixture.archive_name),
            "gh should verify downloaded archive path, got: {}",
            logged_args[2]
        );
        assert_eq!(logged_args[3], "--repo");
        assert_eq!(logged_args[4], "denster32/mercury-cli");
    }

    #[test]
    fn install_script_verify_provenance_fails_when_gh_returns_nonzero() {
        let fixture = create_fixture();
        write_executable(
            &fixture.mock_bin_dir.join("gh"),
            "#!/usr/bin/env bash\necho 'mock attestation failure' >&2\nexit 1\n",
        );

        let output = run_installer(&fixture, &["--verify-provenance"], None);
        assert!(
            !output.status.success(),
            "installer must fail when gh attestation verify fails"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("GitHub build provenance verification failed"),
            "stderr should explain provenance verification failure, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.exists(),
            "bin-dir must not be created or modified when provenance verification fails"
        );
    }

    #[test]
    fn install_script_verify_provenance_fails_when_gh_is_missing() {
        let fixture = create_fixture();
        let restricted_bin = fixture._temp.path().join("restricted-bin");
        fs::create_dir_all(&restricted_bin).expect("should create restricted_bin");

        for tool in [
            "bash", "tar", "install", "python3", "uname", "mktemp", "rm", "mkdir", "ln",
            "basename", "cp",
        ] {
            if let Some(src) = find_in_path(tool) {
                let dst = restricted_bin.join(tool);
                if !dst.exists() {
                    symlink(src, dst).expect("should symlink required tool");
                }
            }
        }
        symlink(
            fixture.mock_bin_dir.join("curl"),
            restricted_bin.join("curl"),
        )
        .expect("should symlink mock curl");

        let output = run_installer(
            &fixture,
            &["--verify-provenance"],
            Some(restricted_bin.to_str().expect("utf-8 path")),
        );
        assert!(
            !output.status.success(),
            "installer must fail when --verify-provenance is used without gh"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("missing required command: gh"),
            "stderr should report missing gh command, got: {stderr}"
        );
        assert!(
            !fixture.bin_dir.exists(),
            "bin-dir must not be created or modified when gh is missing"
        );
    }
}
