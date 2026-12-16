"""Finding coverage logic for research and perspective findings.

Placed beside pitfalls.py.  Imports from coverage_helpers.
Does not import from pitfalls.py.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from refactory_dsh import coverage_helpers

# Greedy id pattern: FND-step-2-3 parses as slug='step-2', n=3.
FND_ID_RE = re.compile(r'(?<!\w)FND-([a-z0-9]+(?:-[a-z0-9]+)*)-(\d+)(?!\d)')


def parse_fnd_id(text: str) -> list[tuple[str, str, int]]:
    """Extract all (full_id, slug, n) tuples from a line.

    Uses FND_ID_RE, which is greedy: FND-step-2-3 parses as
    (full_id='FND-step-2-3', slug='step-2', n=3).
    """
    results: list[tuple[str, str, int]] = []
    for m in FND_ID_RE.finditer(text):
        results.append((m.group(0), m.group(1), int(m.group(2))))
    return results


def _strip_md_decoration(line: str) -> str:
    """Strip leading markdown decoration from a line for definition detection.

    Accepts leading ``#``, ``-``, ``*``, ``+``, ``1.``, ``>``, ``**``, backticks.
    """
    s = line
    changed = True
    while changed:
        s = s.lstrip()
        if not s:
            break
        changed = False
        # heading hashes
        if s[0] == '#':
            s = s.lstrip('#')
            changed = True
        # blockquote
        elif s[0] == '>':
            s = s[1:]
            changed = True
        # bold **
        elif s.startswith('**'):
            s = s[2:]
            changed = True
        # bullet: -, *, + followed by whitespace
        elif s[0] in '-*+' and len(s) > 1 and s[1] in ' \t':
            s = s[1:]
            changed = True
        # single italic *
        elif s[0] == '*':
            s = s[1:]
            changed = True
        # backtick
        elif s[0] == '`':
            s = s[1:]
            changed = True
        # numbered list: N. ...
        else:
            m = re.match(r'\d+\.\s', s)
            if m:
                s = s[m.end():]
                changed = True
    return s


def definitions(text: str) -> list[tuple[str, str, int, str]]:
    """Extract (full_id, slug, n, line_text) for ids at the START of a line
    or heading, tolerating leading markdown decoration.

    A bulleted ``- **FND-api-1** — …`` is a definition.
    Used by both collect_findings and gate_research.
    """
    results: list[tuple[str, str, int, str]] = []
    for line in text.splitlines():
        stripped = _strip_md_decoration(line)
        if not stripped:
            continue
        m = FND_ID_RE.match(stripped)
        if m:
            results.append((m.group(0), m.group(1), int(m.group(2)), line.strip()))
    return results


def slug_mismatch(path: str, file_slug: str,
                  defs: list[tuple[str, str, int, str]]) -> str | None:
    """One problem covering every id in the file at *path* whose slug is not the file's.

    Grouped per file, with the count and an example id: a file whose ids all carry
    another slug once gave one identical line per id (a real run got 100 of them).
    """
    wrong = [(full_id, slug) for full_id, slug, _n, _line in defs if slug != file_slug]
    if not wrong:
        return None
    slugs = ", ".join(f"'{slug}'" for slug in dict.fromkeys(slug for _id, slug in wrong))
    return (f"{path} has {len(wrong)} id(s) whose slug is not the file's slug "
            f"'{file_slug}' (slug {slugs}; for example {wrong[0][0]})")


def _extract_finding_text(line_text: str, full_id: str, full_text: str) -> str:
    """Extract the finding text after the id, falling back to next non-empty line."""
    idx = line_text.find(full_id)
    if idx >= 0:
        after = line_text[idx + len(full_id):]
        # Strip closing bold/backtick markers and separators
        after = re.sub(r'^[\s*`]*[—–:]\s*', '', after)
        after = re.sub(r'^[\s*`]+', '', after)
        after = after.rstrip('*`').rstrip()
        if after:
            return after
    # Fall back to the next non-empty line in the full text
    lines = full_text.splitlines()
    found_line = False
    for line in lines:
        if found_line and line.strip():
            return line.strip()
        if full_id in line:
            found_line = True
    return ''


def collect_findings(
    workdir: Path, detail_dirs: list[str],
) -> tuple[list[dict], list[str]]:
    """Scan the given directories for FND-<slug>-<n> ids.

    Returns (findings, blocking_problems).

    Each finding is {'id': str, 'source_file': str, 'text': str, 'slug': str}.
    A file with no definitions counts as one finding whose id is its path.
    Slug mismatches and duplicate ids are blocking_problems.
    """
    findings: list[dict] = []
    blocking: list[str] = []
    seen_ids: dict[str, str] = {}  # id → source_file

    for detail_dir in detail_dirs:
        dir_path = workdir / detail_dir.rstrip('/')
        if not dir_path.is_dir():
            continue
        for md_file in sorted(dir_path.glob("*.md")):
            rel_path = f"{detail_dir.rstrip('/')}/{md_file.name}"
            file_stem = md_file.stem
            text = md_file.read_text()
            defs = definitions(text)

            if not defs:
                # File with no definitions → one finding whose id is its path
                findings.append({
                    'id': rel_path,
                    'source_file': rel_path,
                    'text': '',
                    'slug': file_stem,
                })
                continue

            mismatch = slug_mismatch(rel_path, file_stem, defs)
            if mismatch:
                blocking.append(mismatch)
            for full_id, slug, n, line_text in defs:
                finding_text = _extract_finding_text(line_text, full_id, text)

                findings.append({
                    'id': full_id,
                    'source_file': rel_path,
                    'text': finding_text,
                    'slug': slug,
                })

                # Check for duplicates
                if full_id in seen_ids:
                    blocking.append(
                        f"duplicate id {full_id}: found in "
                        f"{seen_ids[full_id]} and {rel_path}"
                    )
                seen_ids[full_id] = rel_path

    return (findings, blocking)


def finding_coverage(
    document_text: str, findings: list[dict],
    section_heading: str = 'Research and perspective findings', source: str = '',
) -> tuple[list[str], list[str], list[str]]:
    """Check finding id coverage in the named section.

    Returns (addressed, set_aside, missing).

    Coverage matching uses full-id equality: parse each section line with
    parse_fnd_id and compare whole ids.
    """
    section = coverage_helpers.extract_section(document_text, section_heading)
    sites = coverage_helpers.site_paths(document_text, source=source)
    hdgs = coverage_helpers.headings(document_text)

    addressed: list[str] = []
    set_aside: list[str] = []
    missing: list[str] = []
    rows = section.splitlines()
    # What starts another entry: any finding id. An entry written as a heading reads on
    # to the next one (`coverage_helpers.entry_lines`, dm-219).
    entry_ids = re.compile("|".join([FND_ID_RE.pattern] + [
        re.escape(f['id']) for f in findings if not FND_ID_RE.search(f['id'])]))

    for f in findings:
        fid = f['id']
        # Find the entries in section that name this full id.
        found_lines: list[str] = []
        for index, line in enumerate(rows):
            if FND_ID_RE.search(fid):
                # FND-style id: match by full-id equality via parse_fnd_id
                named = any(parsed_id == fid for parsed_id, _, _ in parse_fnd_id(line))
            else:
                # Path-as-id (e.g. 'strategy/bar.md'): match by exact string
                # containment in section lines, so the design can address or
                # set aside files that carried no FND definitions.
                named = fid in line
            if named:
                found_lines.extend(coverage_helpers.entry_lines(rows, index, entry_ids))

        if not found_lines:
            missing.append(fid)
            continue

        entry_text = "\n".join(found_lines)

        sa_match = coverage_helpers.SET_ASIDE_RE.search(entry_text)
        if sa_match and sa_match.group(1).strip():
            set_aside.append(fid)
            continue

        if coverage_helpers.has_valid_reference(entry_text, sites, hdgs):
            addressed.append(fid)
        else:
            missing.append(fid)

    return (addressed, set_aside, missing)


def finding_coverage_from_json(
    strategy_text: str, findings: list[dict],
) -> tuple[list[str], list[str], list[str]]:
    """For create mode: parse the 'findings' field of strategy.json.

    Returns (addressed, set_aside, missing).

    Parses the {…} slice the way _review does (create_ops.py). Never raises —
    returns all-missing on parse error.
    """
    try:
        payload = json.loads(
            strategy_text[strategy_text.index("{"):strategy_text.rindex("}") + 1]
        )
    except (ValueError, json.JSONDecodeError):
        return ([], [], [f['id'] for f in findings])

    findings_map = payload.get('findings') or {}
    if not isinstance(findings_map, dict):
        return ([], [], [f['id'] for f in findings])

    # Build set of declared node ids and knob names
    declared_names: set[str] = set()
    for n in payload.get('nodes', []):
        if isinstance(n, dict) and 'id' in n:
            declared_names.add(str(n['id']))
    for k in payload.get('knobs', []):
        if isinstance(k, dict) and 'name' in k:
            declared_names.add(str(k['name']))

    addressed: list[str] = []
    set_aside: list[str] = []
    missing: list[str] = []

    for f in findings:
        fid = f['id']
        desc = findings_map.get(fid)
        if desc is None:
            missing.append(fid)
            continue
        desc = str(desc).strip()
        if not desc:
            missing.append(fid)
            continue

        sa_match = coverage_helpers.SET_ASIDE_RE.search(desc)
        if sa_match and sa_match.group(1).strip():
            set_aside.append(fid)
            continue

        # Check if description names a declared node or knob as whole token
        found_name = False
        for name in declared_names:
            if re.search(r'\b' + re.escape(name) + r'\b', desc):
                found_name = True
                break

        if found_name:
            addressed.append(fid)
        else:
            missing.append(fid)

    return (addressed, set_aside, missing)


def brief_set_aside_details(
    strategy_text: str, findings: list[dict],
) -> list[dict[str, str]]:
    """Brief-ask findings the strategy set aside: perspective findings (from strategy/)
    whose coverage entry is ``[set-aside: reason]``.

    Returns ``[{id, text, reason, source_file}]``.  Empty when there are no perspective
    set-asides.  Used by ``create_ops.review_design`` to show them on the approval card.
    """
    try:
        payload = json.loads(
            strategy_text[strategy_text.index("{"):strategy_text.rindex("}") + 1]
        )
    except (ValueError, json.JSONDecodeError):
        return []
    findings_map = payload.get('findings') or {}
    if not isinstance(findings_map, dict):
        return []
    result: list[dict[str, str]] = []
    for f in findings:
        fid = f['id']
        source = f.get('source_file', '')
        if not source.startswith('strategy/'):
            continue
        desc = str(findings_map.get(fid) or '').strip()
        if not desc:
            continue
        sa_match = coverage_helpers.SET_ASIDE_RE.search(desc)
        if sa_match and sa_match.group(1).strip():
            result.append({
                'id': fid,
                'text': f.get('text', ''),
                'reason': sa_match.group(1).strip(),
                'source_file': source,
            })
    return result


def gate_problems(ctx: Any, document: str = 'design.md') -> list[str]:
    """Single entry point for gates.

    Called as:
        problems.extend(findings_coverage.gate_problems(ctx))
        problems.extend(findings_coverage.gate_problems(ctx, document='strategy.json'))

    Discovery: reads getattr(ctx, 'declared_reads', ()) and picks entries ending
    in '/'. If none, sets a fact and returns [].
    """
    detail_dirs = [r for r in getattr(ctx, 'declared_reads', ()) if r.endswith('/')]
    if not detail_dirs:
        ctx.set_fact('finding_coverage',
                     "findings check skipped: no detail-file directories "
                     "in this gate's reads")
        return []

    findings, blocking = collect_findings(ctx.workdir, detail_dirs)
    if blocking:
        return blocking

    if not findings:
        ctx.set_fact('finding_coverage',
                     "finding coverage: no findings found in detail files")
        return []

    if document == 'strategy.json':
        doc_text = ctx.read_text('strategy.json') if ctx.exists('strategy.json') else ''
        addressed, set_aside, missing_ids = finding_coverage_from_json(
            doc_text, findings)
    else:
        doc_text = ctx.read_text('design.md') if ctx.exists('design.md') else ''
        addressed, set_aside, missing_ids = finding_coverage(
            doc_text, findings,
            source=str(ctx.facts.get('source') or ctx.facts.get('artifact') or ''))

    # Build coverage fact
    coverage_lines: list[str] = []
    for f in findings:
        fid = f['id']
        if fid in addressed:
            coverage_lines.append(f"  {fid}: addressed")
        elif fid in set_aside:
            coverage_lines.append(f"  {fid}: set aside")
        else:
            coverage_lines.append(f"  {fid}: MISSING")
    if coverage_lines:
        ctx.set_fact('finding_coverage',
                     "Finding coverage:\n" + "\n".join(coverage_lines))

    # Build problem strings for missing findings
    problems: list[str] = []
    finding_by_id = {f['id']: f for f in findings}
    for mid in missing_ids:
        f = finding_by_id.get(mid, {})
        text = f.get('text', '')
        source = f.get('source_file', '')
        problems.append(
            f'research/perspective finding not addressed: {mid} '
            f'"{text}" (from {source})'
        )

    return problems
