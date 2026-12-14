"""'Always allow' rules for agent actions that need approval.

When an action needs approval, the card offers rules built from it:

- **Commands** (``run_command``) are split into their pieces (pipes, ``&&``, ``||``, ``;``,
  ``&``, new lines) and each piece is offered as "always allow ``git clone``" or "always allow
  ``echo``" (program, plus its subcommand for tools like git, npm or pip). A command runs without
  asking only when *every* piece matches a rule and none is risky.
- **File edits** (``write_file``, ``edit_file``): "always allow edits in ``src/``" (per
  workspace).
- **Other tools** (GitHub, connected apps): "always allow <tool>", never for tools marked
  destructive.

Risky pieces are never offered and never allowed by a rule: deleting files, sudo, shells
running code (``bash -c``, ``eval``), wrappers that run other commands (``xargs``, ``env``),
force-pushes and other history rewrites, command substitution, and redirects that write
outside the workspace. Rules apply everywhere (``global``) or in one workspace
(``workspace:<name>``).
"""

import posixpath
import re
import time
from dataclasses import dataclass, field

from app.db import Database, new_id

COMMAND_TOOLS = {"run_command"}
FILE_TOOLS = {"write_file", "edit_file"}

# Programs whose first word after options is the interesting part (git *clone*, npm *test*).
SUBCOMMANDS = {
    "git", "npm", "pnpm", "yarn", "bun", "npx", "pip", "pip3", "uv", "cargo", "go", "docker",
    "gh", "dotnet", "poetry", "apt", "apt-get", "brew", "make", "kubectl", "deno", "rustup",
}  # fmt: skip
# Never ruled: they delete, escalate, or run whatever they're given.
RISKY_PROGRAMS = {
    "rm", "rmdir", "sudo", "su", "doas", "dd", "shred", "shutdown", "reboot", "halt", "poweroff",
    "kill", "killall", "pkill", "eval", "exec", "source", ".", "bash", "sh", "zsh", "dash", "fish",
    "ksh", "env", "xargs", "nohup", "timeout", "time", "nice", "watch", "parallel", "find",
    "chroot", "mount", "umount", "crontab", "systemctl", "service", "iptables", "passwd",
    "useradd", "userdel", "chpasswd", "truncate",
}  # fmt: skip
RISKY_PREFIXES = ("mkfs",)
RECURSIVE_FLAGS = {"-R", "-r", "--recursive"}


class ParseError(ValueError):
    pass


@dataclass
class Piece:
    words: list[str]
    redirects: list[tuple[str, str]] = field(default_factory=list)  # (operator, target)
    complex: bool = False  # command substitution, subshells, process substitution

    @property
    def program(self) -> str:
        return posixpath.basename(self.words[0]) if self.words else ""

    @property
    def subcommand(self) -> str | None:
        if self.program in ("python", "python3") and len(self.words) > 2 and self.words[1] == "-m":
            return f"-m {self.words[2]}"
        if self.program not in SUBCOMMANDS:
            return None
        for word in self.words[1:]:
            if not word.startswith("-"):
                return word
        return None

    @property
    def label(self) -> str:
        return f"{self.program} {self.subcommand}" if self.subcommand else self.program

    def risk(self) -> str | None:
        """Why this piece can't be ruled, or None."""
        if self.complex:
            return "runs a command inside another command"
        if not self.words:
            return "has no program"
        p, args = self.program, self.words[1:]
        if p in RISKY_PROGRAMS or p.startswith(RISKY_PREFIXES):
            return f"{p} can delete, escalate or run anything"
        if p in ("chmod", "chown", "chgrp") and RECURSIVE_FLAGS & set(args):
            return f"recursive {p}"
        if p == "git":
            sub = self.subcommand
            flags = set(args)
            if sub == "push" and (flags & {"-f", "--force", "--mirror", "--delete", "-d"} or any(
                a.startswith(("--force", "+")) for a in args
            )):  # fmt: skip
                return "force-push or deleting remote branches"
            if sub in ("clean", "filter-branch", "filter-repo", "gc", "prune"):
                return f"git {sub} removes data"
            if sub == "reset" and "--hard" in flags:
                return "git reset --hard discards changes"
            if sub in ("checkout", "restore") and "." in args:
                return "discards changes"
            if sub == "branch" and flags & {"-D", "--delete", "-d"}:
                return "deletes branches"
        if p in ("python", "python3", "node", "perl", "ruby", "php") and flags_with_code(args):
            return f"{p} runs code given on the command line"
        for op, target in self.redirects:
            if ">" in op and not inside_workspace(target):
                return f"writes outside the workspace ({target})"
        return None


def flags_with_code(args: list[str]) -> bool:
    return any(a in ("-c", "-e", "--eval", "-r", "-E") for a in args)


def inside_workspace(path: str) -> bool:
    if path in ("/dev/null", "&1", "&2", "1", "2"):
        return True
    if not path or path.startswith(("/", "~", "$")):
        return False
    norm = posixpath.normpath(path)
    return not (norm == ".." or norm.startswith("../"))


def split_command(command: str) -> list[Piece]:
    """Split a shell command line into simple commands. Quotes are honored; anything the
    splitter can't follow (command substitution, subshells, here-docs) marks its piece
    complex, so it's never allowed by a rule."""
    pieces: list[Piece] = []
    current = Piece(words=[])
    word: list[str] = []
    in_word = False
    redirect: str | None = None  # an operator waiting for its target word
    i, n = 0, len(command)

    def end_word() -> None:
        nonlocal word, in_word, redirect
        if in_word:
            text = "".join(word)
            if redirect is not None:
                current.redirects.append((redirect, text))
                redirect = None
            else:
                current.words.append(text)
        word, in_word = [], False

    def end_piece() -> None:
        nonlocal current
        end_word()
        if redirect is not None:
            raise ParseError("redirect without a target")
        # Leading VAR=value assignments aren't the program.
        while current.words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", current.words[0]):
            current.words.pop(0)
        if current.words or current.redirects or current.complex:
            pieces.append(current)
        current = Piece(words=[])

    while i < n:
        c = command[i]
        two = command[i : i + 2]
        if c == "\\" and i + 1 < n:
            if command[i + 1] != "\n":  # a backslash-newline just continues the line
                word.append(command[i + 1])
                in_word = True
            i += 2
        elif c == "'":
            j = command.find("'", i + 1)
            if j < 0:
                raise ParseError("unclosed quote")
            word.append(command[i + 1 : j])
            in_word = True
            i = j + 1
        elif c == '"':
            j, buf = i + 1, []
            while j < n and command[j] != '"':
                if command[j] == "\\" and j + 1 < n:
                    buf.append(command[j + 1])
                    j += 2
                    continue
                if command[j] == "`" or command.startswith("$(", j):
                    current.complex = True
                buf.append(command[j])
                j += 1
            if j >= n:
                raise ParseError("unclosed quote")
            word.append("".join(buf))
            in_word = True
            i = j + 1
        elif c == "`" or two in ("$(", "<(", ">(") or c in "()" or two == "<<":
            current.complex = True
            word.append(c)
            in_word = True
            i += 1
        elif two in ("&&", "||", "|&"):
            end_piece()
            i += 2
        elif c in "|;&\n" and two != "&>":
            end_piece()
            i += 1
        elif c in "<>" or two == "&>":
            # "2>" / "1>": a file-descriptor number right before the operator isn't a word.
            if in_word and "".join(word).isdigit():
                word, in_word = [], False
            else:
                end_word()
            op = two if two in (">>", ">&", "&>") else c
            redirect = op
            i += len(op)
        elif c in " \t":
            end_word()
            i += 1
        else:
            word.append(c)
            in_word = True
            i += 1
    end_piece()
    return pieces


# ---------------------------------------------------------------------------- rules


def _norm_prefix(path: str) -> str | None:
    """A workspace-relative folder ("src/"), "" for the whole workspace, None if outside."""
    if not inside_workspace(path or "."):
        return None
    norm = posixpath.normpath(path or ".")
    return "" if norm == "." else norm.rstrip("/") + "/"


def _file_folder(path: str) -> str | None:
    if not inside_workspace(path or ""):
        return None
    folder = posixpath.dirname(posixpath.normpath(path))
    return _norm_prefix(folder or ".")


@dataclass
class Offer:
    """A rule the approval card can offer."""

    label: str
    kind: str  # command, file or tool
    tool: str
    program: str | None = None
    subcommand: str | None = None
    path_prefix: str | None = None
    workspace_only: bool = False  # file rules only make sense inside one workspace

    def public(self) -> dict:
        return {"label": self.label, "kind": self.kind, "workspace_only": self.workspace_only}


class ApprovalRules:
    def __init__(self, db: Database):
        self.db = db

    # -- storage

    def all(self) -> list[dict]:
        with self.db.connect() as db:
            rows = db.execute("SELECT * FROM approval_rules ORDER BY created_at").fetchall()
        return [dict(r) | {"label": _label(dict(r))} for r in rows]

    def add(self, offer: Offer, scope: str) -> dict:
        if offer.workspace_only and not scope.startswith("workspace:"):
            raise ValueError("File rules apply in one workspace.")
        row = {
            "id": new_id(),
            "kind": offer.kind,
            "tool": offer.tool,
            "program": offer.program,
            "subcommand": offer.subcommand,
            "path_prefix": offer.path_prefix,
            "scope": scope,
            "created_at": time.time(),
        }
        with self.db.connect() as db:
            existing = db.execute(
                "SELECT id FROM approval_rules WHERE kind = ? AND tool = ? AND program IS ? AND "
                "subcommand IS ? AND path_prefix IS ? AND scope = ?",
                (row["kind"], row["tool"], row["program"], row["subcommand"], row["path_prefix"],
                 scope),
            ).fetchone()  # fmt: skip
            if existing:
                row["id"] = existing["id"]
            else:
                db.execute(
                    "INSERT INTO approval_rules (id, kind, tool, program, subcommand, path_prefix, "
                    "scope, created_at) VALUES (:id, :kind, :tool, :program, :subcommand, "
                    ":path_prefix, :scope, :created_at)",
                    row,
                )
        return row | {"label": _label(row)}

    def delete(self, rule_id: str) -> bool:
        with self.db.connect() as db:
            return db.execute("DELETE FROM approval_rules WHERE id = ?", (rule_id,)).rowcount > 0

    def _for(self, workspace: str | None) -> list[dict]:
        scopes = ["global"] + ([f"workspace:{workspace}"] if workspace else [])
        marks = ",".join("?" * len(scopes))
        with self.db.connect() as db:
            rows = db.execute(f"SELECT * FROM approval_rules WHERE scope IN ({marks})", scopes)  # noqa: S608 (fixed placeholders)
            return [dict(r) for r in rows.fetchall()]

    # -- deciding

    def allowed_by(
        self, tool: str, args: dict, workspace: str | None, destructive: bool = False
    ) -> str | None:
        """The rule(s) that let this call run without asking, as a label; None to ask."""
        rules = self._for(workspace)
        if not rules:
            return None
        if tool in COMMAND_TOOLS:
            try:
                pieces = split_command(str(args.get("command", "")))
            except ParseError:
                return None
            if not pieces or any(p.risk() for p in pieces):
                return None
            labels = []
            for piece in pieces:
                rule = next(
                    (r for r in rules if r["kind"] == "command" and r["program"] == piece.program
                     and (r["subcommand"] is None or r["subcommand"] == piece.subcommand)),
                    None,
                )  # fmt: skip
                if rule is None:
                    return None
                labels.append(_label(rule))
            return ", ".join(dict.fromkeys(labels))
        if tool in FILE_TOOLS:
            path = str(args.get("path", ""))
            if not inside_workspace(path):
                return None
            norm = posixpath.normpath(path)
            rule = next(
                (
                    r
                    for r in rules
                    if r["kind"] == "file" and norm.startswith(r["path_prefix"] or "")
                ),
                None,
            )
            return _label(rule) if rule else None
        if destructive:
            return None
        rule = next((r for r in rules if r["kind"] == "tool" and r["tool"] == tool), None)
        return _label(rule) if rule else None

    @staticmethod
    def offers(tool: str, args: dict, destructive: bool = False, title: str = "") -> list[Offer]:
        """Rules worth offering on the approval card for this call."""
        if tool in COMMAND_TOOLS:
            try:
                pieces = split_command(str(args.get("command", "")))
            except ParseError:
                return []
            out: dict[str, Offer] = {}
            for p in pieces:
                if p.risk() is None and p.label not in out:
                    out[p.label] = Offer(
                        label=f"Always allow `{p.label}`",
                        kind="command",
                        tool="run_command",
                        program=p.program,
                        subcommand=p.subcommand,
                    )
            return list(out.values())
        if tool in FILE_TOOLS:
            folder = _file_folder(str(args.get("path", "")))
            if folder is None:
                return []
            offers = []
            if folder:
                offers.append(Offer(f"Always allow edits in `{folder}`", "file", "edit",
                                    path_prefix=folder, workspace_only=True))  # fmt: skip
            offers.append(Offer("Always allow edits anywhere in this workspace", "file", "edit",
                                path_prefix="", workspace_only=True))  # fmt: skip
            return offers
        if destructive:
            return []
        return [Offer(f"Always allow {title or tool}", "tool", tool)]


def risks(command: str) -> list[str]:
    """Why parts of a command can't be ruled, for the card ("rm can delete...")."""
    try:
        out = []
        for p in split_command(command):
            if r := p.risk():
                out.append(r if r.startswith(p.program) else f"{p.label}: {r}")
        return out
    except ParseError as exc:
        return [f"couldn't read the command ({exc})"]


def _label(rule: dict) -> str:
    where = "" if rule["scope"] == "global" else f" in {rule['scope'].split(':', 1)[1]}"
    if rule["kind"] == "command":
        cmd = rule["program"] + (f" {rule['subcommand']}" if rule["subcommand"] else "")
        return f"`{cmd}`{where}"
    if rule["kind"] == "file":
        return f"edits in `{rule['path_prefix'] or './'}`{where}"
    return f"{rule['tool']}{where}"
