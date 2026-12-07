#!/usr/bin/env python3
"""Back up a remote directory using native Python SSH and archive libraries.

Paramiko provides SSH, remote commands, and SFTP. The remote host is queried for
7z, tar+xz, zip, tar+bzip2, tar+gzip, and tar, in that order. Broadly supported
codecs and conservative settings are preferred over maximum compression.

Python 3.12+ is required. Install third-party packages from requirements.txt.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import signal
import stat
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Sequence

try:
    import paramiko
except ImportError:  # Keep --help usable before dependencies are installed.
    paramiko = None  # type: ignore[assignment]

try:
    import py7zr
except ImportError:  # Only required when 7z is selected.
    py7zr = None  # type: ignore[assignment]


ARCHIVE_MARKER = "__REMOTE_ARCHIVE__="
REMOTE_ARCHIVE_SCRIPT = r"""set -eu

source_dir=$1
workdir=$2
archive=$3
kind=$4
tool=$5

[ -d "$source_dir" ] || {
    printf 'Remote path is not a directory: %s\n' "$source_dir" >&2
    exit 2
}
[ -r "$source_dir" ] && [ -x "$source_dir" ] || {
    printf 'Remote directory is not readable/searchable: %s\n' "$source_dir" >&2
    exit 2
}

umask 077
mkdir -m 700 -- "$workdir"
workbase=${workdir##*/}

cleanup_remote_on_failure() {
    status=$?
    trap - EXIT INT TERM HUP
    if [ "$status" -ne 0 ]; then
        rm -rf -- "$workdir"
    fi
    exit "$status"
}
trap cleanup_remote_on_failure EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

cd -P -- "$source_dir"
# The exclusion prevents self-inclusion when the workdir is inside the source.
case $kind in
    7z)
        # Force decoder-compatible LZMA2 and disable automatic BCJ/BCJ2/etc filters.
        # mx=7 balances compression and resource usage; snl preserves symlinks.
        "$tool" a -t7z -m0=lzma2 -mf=off -mx=7 -snl \
            "$archive" . -xr!"$workbase" >/dev/null
        ;;
    tar.xz)
        XZ_OPT=-6 tar -cJf "$archive" \
            --exclude="$workbase" --exclude="*/$workbase" .
        ;;
    zip)
        zip -6 -r -q -y "$archive" . \
            -x "*/$workbase/*" "*/$workbase/" "$workbase/*" "$workbase/"
        ;;
    tar.bz2)
        BZIP2=-6 tar -cjf "$archive" \
            --exclude="$workbase" --exclude="*/$workbase" .
        ;;
    tar.gz)
        GZIP=-6 tar -czf "$archive" \
            --exclude="$workbase" --exclude="*/$workbase" .
        ;;
    tar)
        tar -cf "$archive" \
            --exclude="$workbase" --exclude="*/$workbase" .
        ;;
    *)
        printf 'Unsupported remote archive kind: %s\n' "$kind" >&2
        exit 2
        ;;
esac

[ -s "$archive" ] || {
    printf '%s\n' 'Remote archive is empty or was not created.' >&2
    exit 1
}

trap - EXIT INT TERM HUP
printf '__REMOTE_ARCHIVE__=%s\n' "$archive"
"""


class BackupError(RuntimeError):
    """An expected backup failure with a user-readable message."""


class TerminationRequested(RuntimeError):
    """A termination signal was received."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"Received signal {signum}.")
        self.signum = signum


@dataclass(frozen=True)
class ArchiveFormat:
    kind: str
    suffix: str
    description: str
    tool: str = ""


@dataclass(frozen=True)
class RemoteResult:
    returncode: int
    stdout: str
    stderr: str


class NativeSSH:
    """Small Paramiko wrapper for commands, SFTP downloads, and cleanup."""

    def __init__(self, args: argparse.Namespace, identity_file: Path | None) -> None:
        if paramiko is None:
            raise BackupError(
                "Paramiko is not installed. Run: python3 -m pip install -r requirements.txt"
            )

        self.args = args
        self.identity_file = identity_file
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()

        strict_host_keys = os.environ.get("SSH_STRICT_HOST_KEY_CHECKING", "accept-new")
        if strict_host_keys == "yes":
            self.client.set_missing_host_key_policy(paramiko.RejectPolicy())
        elif strict_host_keys == "accept-new":
            self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        else:
            raise BackupError("SSH_STRICT_HOST_KEY_CHECKING must be accept-new or yes")

        self.connect_timeout = int(os.environ.get("SSH_CONNECT_TIMEOUT", "15"))
        if self.connect_timeout <= 0:
            raise BackupError("SSH_CONNECT_TIMEOUT must be a positive integer")

        try:
            self.ssh_port = int(os.environ.get("SSH_PORT", "22"))
        except ValueError as exc:
            raise BackupError("SSH_PORT must be an integer from 1 to 65535") from exc
        if not 1 <= self.ssh_port <= 65535:
            raise BackupError("SSH_PORT must be an integer from 1 to 65535")

    def connect(self) -> None:
        options: dict[str, object] = {
            "hostname": self.args.host,
            "port": self.ssh_port,
            "username": self.args.username,
            "timeout": self.connect_timeout,
            "banner_timeout": self.connect_timeout,
            "auth_timeout": self.connect_timeout,
            "compress": False,
        }

        if self.args.password:
            options.update(
                password=self.args.password,
                allow_agent=False,
                look_for_keys=False,
            )
        elif self.identity_file is not None:
            options.update(
                key_filename=str(self.identity_file),
                allow_agent=True,
                look_for_keys=False,
            )
        else:
            options.update(allow_agent=True, look_for_keys=True)

        try:
            self.client.connect(**options)
        except Exception as exc:
            if paramiko is not None and isinstance(
                exc, paramiko.PasswordRequiredException
            ):
                raise BackupError(
                    "The identity file is encrypted. Load it into ssh-agent instead "
                    "of supplying it directly."
                ) from exc
            raise BackupError(f"SSH connection or authentication failed: {exc}") from exc

    def execute(self, command: str, *, script: str | None = None) -> RemoteResult:
        try:
            stdin, stdout, stderr = self.client.exec_command(command)
            if script is not None:
                stdin.write(script)
            stdin.channel.shutdown_write()
            stdout_text = stdout.read().decode("utf-8", errors="replace")
            stderr_text = stderr.read().decode("utf-8", errors="replace")
            returncode = stdout.channel.recv_exit_status()
            return RemoteResult(returncode, stdout_text, stderr_text)
        except Exception as exc:
            raise BackupError(f"Remote command failed: {exc}") from exc

    def download(self, remote_archive: str, local_archive: Path) -> None:
        try:
            with self.client.open_sftp() as sftp:
                sftp.get(remote_archive, str(local_archive))
        except Exception as exc:
            raise BackupError(f"SFTP download failed: {exc}") from exc

    def remove_remote_tree(self, remote_directory: str) -> None:
        command = f"rm -rf -- {shlex.quote(remote_directory)}"
        result = self.execute(command)
        if result.returncode != 0:
            detail = result.stderr.strip()
            suffix = f": {detail}" if detail else ""
            raise BackupError(
                f"Could not remove remote temporary directory {remote_directory}{suffix}"
            )

    def close(self) -> None:
        self.client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Back up a remote directory over native Python SSH/SFTP. Select the "
            "best installed remote archiver, download it, run best-effort integrity "
            "checks, and overlay its contents onto the destination."
        ),
        epilog=(
            "Remote format preference: 7z, tar.xz, ZIP, tar.bz2, tar.gz, tar.\n"
            "7z is forced to LZMA2 with executable filters disabled; other formats "
            "use conservative level-6 compression for broad compatibility.\n\n"
            "Examples:\n"
            "  Password authentication:\n"
            "    %(prog)s -u alice -p 'secret' -H server.example \\\n"
            "      -d /var/www -b ./backups/www\n\n"
            "  Identity-file authentication:\n"
            "    %(prog)s -u alice -i ~/.ssh/id_ed25519 -H server.example \\\n"
            "      -d /var/www -b ./backups/www\n\n"
            "  ssh-agent/default-key authentication (omit both -p and -i):\n"
            "    %(prog)s -u alice -H server.example \\\n"
            "      -d /var/www -b ./backups/www\n\n"
            "-p/--password and -i/--identity-file are mutually exclusive. "
            "Omit both to use ssh-agent and OpenSSH's default keys.\n\n"
            "Optional environment variables:\n"
            "  SSH_PORT                       Default: 22\n"
            "  SSH_CONNECT_TIMEOUT            Default: 15 seconds\n"
            "  SSH_STRICT_HOST_KEY_CHECKING   Default: accept-new (or use yes)\n\n"
            "Install dependencies with: python3 -m pip install -r requirements.txt\n"
            "WARNING: command-line passwords may be retained in shell history "
            "and exposed in process listings. Prefer an identity file or agent."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-u", "--username", required=True, metavar="USER", help="SSH username"
    )
    authentication = parser.add_mutually_exclusive_group()
    authentication.add_argument(
        "-p", "--password", metavar="PASSWORD", help="SSH password"
    )
    authentication.add_argument(
        "-i",
        "--identity-file",
        metavar="FILE",
        help="SSH private-key file",
    )
    parser.add_argument(
        "-H",
        "--host",
        "--hostname",
        dest="host",
        required=True,
        metavar="HOST",
        help="remote IP address or hostname (-H because -h is help)",
    )
    parser.add_argument(
        "-d",
        "--remote-directory",
        required=True,
        metavar="DIR",
        help="absolute remote directory path to back up",
    )
    parser.add_argument(
        "-b",
        "--backup-directory",
        required=True,
        metavar="DIR",
        help="local directory into which the backup is extracted",
    )
    return parser


def print_agent_help() -> None:
    print(
        "ssh-agent is not running or is unreachable. This script will not start it.\n"
        "To start an agent and add a key, run:\n"
        "  eval \"$(ssh-agent -s)\"\n"
        "  ssh-add ~/.ssh/id_ed25519"
    )


def check_agent_when_needed() -> None:
    if paramiko is None:
        return
    if not os.environ.get("SSH_AUTH_SOCK"):
        print_agent_help()
        return

    agent = None
    try:
        agent = paramiko.Agent()
        if not agent.get_keys():
            print(
                "ssh-agent is running but has no usable identities. "
                "Add one with: ssh-add ~/.ssh/id_ed25519"
            )
    except Exception:
        print_agent_help()
    finally:
        if agent is not None:
            agent.close()


def validate_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[Path | None, Path]:
    if not args.username or any(char.isspace() for char in args.username):
        parser.error("username must be nonempty and cannot contain whitespace")
    if not args.host or any(char.isspace() for char in args.host):
        parser.error("host must be nonempty and cannot contain whitespace")
    if not PurePosixPath(args.remote_directory).is_absolute():
        parser.error("remote_directory must be an absolute path")
    if not args.backup_directory:
        parser.error("backup_directory cannot be empty")
    if any(char in args.remote_directory + args.backup_directory for char in "\r\n"):
        parser.error("directory paths cannot contain newline characters")

    identity_file: Path | None = None
    if args.identity_file:
        candidate = Path(args.identity_file).expanduser()
        try:
            identity_file = candidate.resolve(strict=True)
        except OSError as exc:
            parser.error(f"cannot access identity file {candidate}: {exc}")
        if not identity_file.is_file() or not os.access(identity_file, os.R_OK):
            parser.error(f"identity file is not a readable regular file: {identity_file}")

    backup_directory = Path(args.backup_directory).expanduser()
    try:
        backup_directory.mkdir(parents=True, exist_ok=True)
        backup_directory = backup_directory.resolve(strict=True)
    except OSError as exc:
        parser.error(f"cannot create/access backup directory {backup_directory}: {exc}")

    return identity_file, backup_directory


def detect_archive_format(ssh: NativeSSH) -> ArchiveFormat:
    detection_script = r"""for tool in 7z 7za 7zr tar xz zip bzip2 gzip; do
    tool_path=$(command -v "$tool" 2>/dev/null) || continue
    [ -n "$tool_path" ] || continue
    printf '%s=%s\n' "$tool" "$tool_path"
done
"""
    result = ssh.execute("sh -s", script=detection_script)
    if result.returncode != 0:
        raise BackupError(f"Could not detect remote archiving tools: {result.stderr}")

    tools: dict[str, str] = {}
    for line in result.stdout.splitlines():
        tool, separator, tool_path = line.partition("=")
        if separator and tool and tool_path:
            tools[tool] = tool_path

    if tools:
        print("Remote archiving tools found:")
        for tool in sorted(tools):
            print(f"  {tool}: {tools[tool]}")

    if py7zr is not None:
        for tool in ("7z", "7za", "7zr"):
            if tool in tools:
                tool_path = tools[tool]
                description = f"{tool} at {tool_path} (LZMA2, executable filters disabled)"
                return ArchiveFormat("7z", ".7z", description, tool_path)
    if {"tar", "xz"}.issubset(tools):
        description = f"tar at {tools['tar']} with xz at {tools['xz']} (-6)"
        return ArchiveFormat("tar.xz", ".tar.xz", description)
    if "zip" in tools:
        description = f"ZIP at {tools['zip']} (Deflate, level 6)"
        return ArchiveFormat("zip", ".zip", description)
    if {"tar", "bzip2"}.issubset(tools):
        description = f"tar at {tools['tar']} with bzip2 at {tools['bzip2']} (-6)"
        return ArchiveFormat("tar.bz2", ".tar.bz2", description)
    if {"tar", "gzip"}.issubset(tools):
        description = f"tar at {tools['tar']} with gzip at {tools['gzip']} (-6)"
        return ArchiveFormat("tar.gz", ".tar.gz", description)
    if "tar" in tools:
        description = f"uncompressed tar at {tools['tar']} (no compressor found)"
        return ArchiveFormat("tar", ".tar", description)

    raise BackupError(
        "No supported remote archiver found. Install 7z, zip, or tar on the remote host."
    )


def create_remote_archive(
    ssh: NativeSSH, remote_directory: str, remote_workdir: str, archive_format: ArchiveFormat
) -> str:
    remote_archive = f"{remote_workdir}/backup{archive_format.suffix}"
    remote_command = "sh -s -- " + " ".join(
        shlex.quote(value)
        for value in (
            remote_directory,
            remote_workdir,
            remote_archive,
            archive_format.kind,
            archive_format.tool,
        )
    )
    result = ssh.execute(remote_command, script=REMOTE_ARCHIVE_SCRIPT)
    if result.returncode != 0:
        detail = result.stderr.strip()
        if detail:
            print(detail, file=sys.stderr)
        raise BackupError("Remote archiving failed.")

    reported_archive = ""
    for line in result.stdout.splitlines():
        if line.startswith(ARCHIVE_MARKER):
            reported_archive = line[len(ARCHIVE_MARKER):].strip()
    if reported_archive != remote_archive:
        raise BackupError("Remote host returned an invalid or unexpected archive path.")
    return remote_archive


def validate_member_name(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        not name
        or "\x00" in name
        or "\\" in name
        or path.is_absolute()
        or ".." in path.parts
        or re.match(r"^[A-Za-z]:", name)
    ):
        raise BackupError(f"Unsafe path in archive: {name!r}")
    return path


def ensure_local_directory(root: Path, relative_path: PurePosixPath) -> Path:
    current = root
    for part in relative_path.parts:
        if part in {"", "."}:
            continue
        current = current / part
        if current.is_symlink():
            raise BackupError(f"Refusing to traverse existing extraction symlink: {current}")
        if current.exists() and not current.is_dir():
            raise BackupError(f"Cannot replace non-directory extraction path: {current}")
        current.mkdir(exist_ok=True)
        if not os.access(current, os.W_OK | os.X_OK):
            current.chmod(current.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    return current


def prepare_overwrite_target(path: Path) -> int | None:
    """Allow regular-file replacement without deleting any target-dir entry."""
    if path.is_symlink():
        raise BackupError(f"Refusing to overwrite through existing symlink: {path}")
    if path.is_dir():
        raise BackupError(f"Refusing to replace a directory with a file: {path}")
    if path.exists() and not path.is_file():
        raise BackupError(f"Refusing to overwrite special file: {path}")

    previous_mode = None
    if path.exists():
        previous_mode = stat.S_IMODE(path.stat().st_mode)
        if not os.access(path, os.W_OK):
            path.chmod(previous_mode | stat.S_IWUSR)
    return previous_mode


def prepare_new_link(path: Path) -> None:
    if path.is_symlink() or path.exists():
        raise BackupError(
            f"Refusing to replace existing path with a link without deleting it: {path}"
        )


def warn_integrity_check(kind: str, detail: object) -> None:
    print(
        f"WARNING: {kind} integrity validation failed: {detail}. "
        "Continuing with extraction anyway.",
        file=sys.stderr,
    )


def record_extraction_error(errors: list[str], name: str, exc: Exception) -> None:
    errors.append(name)
    print(f"WARNING: Could not extract {name!r}: {exc}", file=sys.stderr)


def finish_extraction(kind: str, errors: list[str]) -> None:
    if errors:
        raise BackupError(
            f"{kind} extraction finished with {len(errors)} failed member(s). "
            "All other members were attempted; see warnings above."
        )


def extract_zip(archive_path: Path, destination: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            paths: dict[str, PurePosixPath] = {}
            symlinks: set[PurePosixPath] = set()

            for member in members:
                path = validate_member_name(member.filename)
                paths[member.filename] = path
                unix_mode = member.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    symlinks.add(path)

            for path in paths.values():
                for parent in path.parents:
                    if parent in symlinks:
                        raise BackupError(
                            f"Archive contains entries below a symlink: {str(parent)!r}"
                        )

            try:
                bad_member = archive.testzip()
                if bad_member is not None:
                    warn_integrity_check("ZIP", f"CRC mismatch in {bad_member!r}")
            except Exception as exc:
                warn_integrity_check("ZIP", exc)

            directory_modes: list[tuple[Path, int]] = []
            errors: list[str] = []
            for member in members:
                try:
                    relative_path = paths[member.filename]
                    if not relative_path.parts:
                        continue
                    unix_mode = member.external_attr >> 16
                    target = destination.joinpath(*relative_path.parts)

                    if member.is_dir() or stat.S_ISDIR(unix_mode):
                        ensure_local_directory(destination, relative_path)
                        directory_modes.append((target, unix_mode & 0o777))
                        continue

                    ensure_local_directory(destination, relative_path.parent)
                    if stat.S_ISLNK(unix_mode):
                        prepare_new_link(target)
                        link_target = os.fsdecode(archive.read(member))
                        os.symlink(link_target, target)
                        continue

                    file_type = stat.S_IFMT(unix_mode)
                    if file_type and not stat.S_ISREG(file_type):
                        raise BackupError(
                            f"Unsupported special file in ZIP: {member.filename!r}"
                        )
                    previous_mode = prepare_overwrite_target(target)
                    with archive.open(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    if unix_mode:
                        target.chmod(unix_mode & 0o777)
                    elif previous_mode is not None:
                        target.chmod(previous_mode)
                except Exception as exc:
                    record_extraction_error(errors, member.filename, exc)

            for directory, mode in reversed(directory_modes):
                if mode:
                    try:
                        directory.chmod(mode)
                    except Exception as exc:
                        record_extraction_error(errors, str(directory), exc)
            finish_extraction("ZIP", errors)
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError(f"ZIP validation/extraction failed: {exc}") from exc


def extract_tar(archive_path: Path, destination: Path) -> None:
    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            members = archive.getmembers()
            for member in members:
                validate_member_name(member.name)

            errors: list[str] = []
            for member in members:
                try:
                    relative_path = validate_member_name(member.name)
                    target = destination.joinpath(*relative_path.parts)
                    ensure_local_directory(destination, relative_path.parent)

                    if member.islnk() or member.issym():
                        prepare_new_link(target)
                    elif member.isreg():
                        prepare_overwrite_target(target)
                    elif target.is_symlink():
                        raise BackupError(
                            f"Refusing to replace existing extraction symlink: {target}"
                        )

                    archive.extract(member, destination, filter="data")
                except Exception as exc:
                    record_extraction_error(errors, member.name, exc)
            finish_extraction("TAR", errors)
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError(f"TAR validation/extraction failed: {exc}") from exc


def extract_7z(archive_path: Path, destination: Path) -> None:
    if py7zr is None:
        raise BackupError("py7zr is required to extract 7z archives.")
    try:
        with py7zr.SevenZipFile(archive_path, mode="r") as archive:
            members = list(archive.files)
            for member in members:
                validate_member_name(member.filename)

            try:
                if archive.test() is False:
                    warn_integrity_check("7z", "archive self-test returned false")
            except Exception as exc:
                warn_integrity_check("7z", exc)

            directory_modes: list[tuple[Path, int]] = []
            errors: list[str] = []
            with tempfile.TemporaryDirectory(prefix="remote-backup-7z-") as staging_name:
                staging = Path(staging_name)
                try:
                    archive.extractall(path=staging)
                except Exception as exc:
                    record_extraction_error(errors, "<7z archive>", exc)

                # Overlay the staged data without replacing the destination tree.
                for member in members:
                    try:
                        relative_path = validate_member_name(member.filename)
                        if not relative_path.parts:
                            continue
                        staged_target = staging.joinpath(*relative_path.parts)
                        target = destination.joinpath(*relative_path.parts)

                        if member.is_directory:
                            ensure_local_directory(destination, relative_path)
                            if member.posix_mode is not None:
                                directory_modes.append((target, member.posix_mode))
                            continue

                        ensure_local_directory(destination, relative_path.parent)
                        if member.is_symlink or member.is_junction:
                            if not staged_target.is_symlink():
                                raise BackupError(
                                    f"7z link was not extracted: {member.filename!r}"
                                )
                            prepare_new_link(target)
                            os.symlink(os.readlink(staged_target), target)
                            continue

                        if member.st_fmt and not stat.S_ISREG(member.st_fmt):
                            raise BackupError(
                                f"Unsupported special file in 7z: {member.filename!r}"
                            )
                        if not staged_target.is_file():
                            raise BackupError(
                                f"7z member data was unavailable: {member.filename!r}"
                            )
                        previous_mode = prepare_overwrite_target(target)
                        with staged_target.open("rb") as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output)
                        if member.posix_mode is not None:
                            target.chmod(member.posix_mode)
                        elif previous_mode is not None:
                            target.chmod(previous_mode)
                    except Exception as exc:
                        record_extraction_error(errors, member.filename, exc)

            for directory, mode in reversed(directory_modes):
                try:
                    directory.chmod(mode)
                except Exception as exc:
                    record_extraction_error(errors, str(directory), exc)
            finish_extraction("7z", errors)
    except BackupError:
        raise
    except Exception as exc:
        raise BackupError(f"7z validation/extraction failed: {exc}") from exc


def extract_archive(
    archive_path: Path, archive_format: ArchiveFormat, destination: Path
) -> None:
    if archive_format.kind == "zip":
        extract_zip(archive_path, destination)
    elif archive_format.kind == "7z":
        extract_7z(archive_path, destination)
    else:
        extract_tar(archive_path, destination)


def run_backup(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    identity_file, backup_directory = validate_arguments(parser, args)
    if not args.password and not args.identity_file:
        check_agent_when_needed()

    ssh: NativeSSH | None = None
    remote_workdir = ""
    local_archive: Path | None = None

    try:
        ssh = NativeSSH(args, identity_file)
        print(f"Connecting to {args.username}@{args.host}...")
        ssh.connect()

        archive_format = detect_archive_format(ssh)
        print(f"Remote archiver selected: {archive_format.description}")
        print(f"Remote source directory: {args.remote_directory}")
        print(f"Local extraction directory: {backup_directory}")

        with tempfile.NamedTemporaryFile(
            prefix="remote-backup-", suffix=archive_format.suffix, delete=False
        ) as temporary_file:
            local_archive = Path(temporary_file.name)
        print(f"Local temporary archive path: {local_archive}")

        remote_workdir = f"/tmp/remote-backup-{secrets.token_hex(8)}"
        remote_archive_path = f"{remote_workdir}/backup{archive_format.suffix}"
        print(f"Remote temporary archive destination: {remote_archive_path}")
        print("Creating remote archive...")
        remote_archive = create_remote_archive(
            ssh, args.remote_directory, remote_workdir, archive_format
        )
        print(f"Remote archive created: {remote_archive}")

        print(f"Downloading {remote_archive} -> {local_archive} via SFTP...")
        ssh.download(remote_archive, local_archive)
        if not local_archive.is_file() or local_archive.stat().st_size == 0:
            raise BackupError("Downloaded archive is missing or empty.")
        print(
            f"Local archive downloaded: {local_archive} "
            f"({local_archive.stat().st_size} bytes)"
        )

        print(f"Validating local archive (integrity checks are best-effort): {local_archive}")
        print(f"Extraction destination (overlay, without deleting existing files): {backup_directory}")
        extract_archive(local_archive, archive_format, backup_directory)
        print(f"Extraction completed: {backup_directory}")
        return backup_directory
    finally:
        cleanup_errors: list[str] = []

        if ssh is not None and remote_workdir:
            print(f"Deleting remote archive and temporary directory: {remote_workdir}")
            try:
                ssh.remove_remote_tree(remote_workdir)
            except BackupError as exc:
                cleanup_errors.append(str(exc))
            else:
                print(f"Deleted remote archive and temporary directory: {remote_workdir}")
        if ssh is not None:
            ssh.close()

        if local_archive is not None:
            try:
                local_archive.unlink(missing_ok=True)
            except OSError as exc:
                cleanup_errors.append(
                    f"Could not remove local archive {local_archive}: {exc}"
                )
            else:
                print(f"Deleted local temporary archive: {local_archive}")

        if cleanup_errors:
            if sys.exc_info()[0] is None:
                raise BackupError("; ".join(cleanup_errors))
            for error in cleanup_errors:
                print(f"WARNING: {error}", file=sys.stderr)


def install_signal_handlers() -> None:
    def handle_signal(signum: int, _frame: object) -> None:
        raise TerminationRequested(signum)

    for signal_name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, signal_name):
            signal.signal(getattr(signal, signal_name), handle_signal)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    install_signal_handlers()

    try:
        backup_directory = run_backup(args, parser)
    except TerminationRequested as exc:
        print(f"Interrupted: {exc}", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        return 130
    except BackupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Backup completed successfully: {backup_directory}")
    print("Remote and local temporary archives were removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
