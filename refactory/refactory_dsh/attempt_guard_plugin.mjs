/** A clone builder's attempt stays in its working tree: its shell may not set it aside.
 *
 * Inserted by `workers.write_patch` (`attempt_guard.plugin_row`) for an agent that works in
 * a prepared clone (`workspace.ask`). The clone's working tree is the node's answer: the
 * run collects its diff from the base when the session ends (`workspace.collect`). A
 * builder that ran `git stash -u && uv run pytest ...` to compare its tests with the base
 * left the clone with no change while the tests ran and its whole attempt in `stash@{0}`:
 * had the session stopped then (its inactivity limit, a stop), the diff would have been
 * empty. The briefing already asks for no revert-and-rerun proofs (`fix_tier.TEST_SCOPE`):
 * the self-check, the full check and test guardedness compare with the base afterwards.
 *
 * So a `bash` call of such a session, by any agent of the worker (subagents too), is
 * refused with the reason when one of its commands would set the working tree aside or
 * replace it wholesale (`refusal`):
 *
 * - `git stash` in any form that saves: bare, `push`, `save`, or options (`-u`, `-a`,
 *   `--include-untracked`, `-- <path>`); `list`, `show`, `pop`, `apply` and `drop` run;
 * - another commit's tree: `git checkout <ref>`, `git checkout -b <name> <start>`,
 *   `git checkout -f`, `git switch <ref>`, `git switch --orphan`, `--discard-changes`;
 *   a new branch at HEAD (`git checkout -b x`, `git switch -c x`) runs;
 * - `git reset --hard` (and `--keep`, `--merge`); a mixed or soft reset runs;
 * - restoring or cleaning more than named files: `git checkout`, `git restore` or
 *   `git clean -f` of the tree, a folder or a pattern (`.`, `src/`, `'*.py'`, `:/`), and
 *   `git clean -f` with no path. A named file is still restored (`git checkout -- f.py`,
 *   `git checkout HEAD f.py`, `git restore f.py`), and `git restore --staged .` runs.
 *
 * Reads run as before: `git diff`, `git status`, `git log`, `git show`, `git stash list`.
 * A command is read as the shell splits it (`segments`): at `;`, `&&`, `||`, `|`, `&`,
 * newlines, subshells, `$( )` and backquotes, with quotes and escapes resolved, comments,
 * redirections and heredoc bodies left out; `bash -c`, `sh -c` and `eval` are read inside,
 * and leading assignments and `env`, `command`, `sudo`, `time`, `nice`, `nohup` and
 * `timeout` are passed over. This keeps an agent's habit from costing it the attempt; it
 * is not a security boundary: a git alias, a script or a variable is not read. Behind it,
 * a clone left with a stash entry is refused at collection with the reason, never
 * collected as an empty or partial diff (`attempt_guard.stash_refusal`).
 *
 * DSH's guards are monotonic (`ctx.tools.guard`): no later listener can let a refused call
 * through. On the dsh backend only: an external worker (codex, Claude Code) runs its own
 * tools, which no DSH guard reaches.
 */
import { statSync } from 'node:fs'
import { basename, resolve } from 'node:path'

export const inject = ['tools']

/** Shells whose `-c` string is read as a command line of its own. */
const SHELLS = new Set(['bash', 'sh', 'zsh', 'dash', 'ksh'])
/** Words that may come before a command without changing which command it is, each with
 * its options that take the next word as their value. */
const PREFIXES = new Map([
  ['env', ['-u', '--unset', '-C', '--chdir']], ['sudo', ['-u', '-g', '-C', '-D', '-h', '-p', '-U']],
  ['nice', ['-n', '--adjustment']], ['timeout', ['-s', '--signal', '-k', '--kill-after']],
  ['exec', ['-a']], ['command', []], ['builtin', []], ['nohup', []], ['time', []],
  ['if', []], ['then', []], ['else', []], ['elif', []], ['while', []], ['until', []], ['do', []],
  ['!', []], ['{', []],
])
const ASSIGNMENT = /^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=/
/** git's options before its subcommand that take the next word as their value (as
 * `git_exe._VALUED`). */
const GIT_VALUED = new Set(['-C', '-c', '--git-dir', '--work-tree', '--namespace', '--exec-path',
  '--config-env'])
/** How deep `bash -c` and `eval` strings are read. */
const DEPTH = 3

/** The simple commands of shell command line `line`, each as its words. */
export function segments(line) {
  const out = []
  let words = []
  let word = null
  let target = false
  const heredocs = []
  const end = () => {
    if (word !== null) {
      if (target) target = false
      else words.push(word)
    }
    word = null
  }
  const close = () => {
    end()
    if (words.length) out.push(words)
    words = []
  }
  const n = line.length
  let i = 0
  while (i < n) {
    const ch = line[i]
    if (ch === "'") {
      const stop = line.indexOf("'", i + 1)
      word = (word ?? '') + line.slice(i + 1, stop < 0 ? n : stop)
      i = stop < 0 ? n : stop + 1
    } else if (ch === '"') {
      let text = ''
      i += 1
      while (i < n && line[i] !== '"') {
        if (line[i] === '\\' && i + 1 < n && '"\\$`\n'.includes(line[i + 1])) {
          if (line[i + 1] !== '\n') text += line[i + 1]
          i += 2
        } else {
          text += line[i]
          i += 1
        }
      }
      word = (word ?? '') + text
      i += 1
    } else if (ch === '\\') {
      if (i + 1 < n && line[i + 1] !== '\n') word = (word ?? '') + line[i + 1]
      i += 2
    } else if (ch === '\n') {
      close()
      i += 1
      // A heredoc's body is text, not commands: its lines end at its delimiter.
      while (heredocs.length && i < n) {
        const stop = line.indexOf('\n', i) < 0 ? n : line.indexOf('\n', i)
        const text = line.slice(i, stop)
        if ((heredocs[0].tabs ? text.replace(/^\t+/, '') : text) === heredocs[0].word) heredocs.shift()
        i = stop + 1
      }
    } else if (ch === ' ' || ch === '\t') {
      end()
      i += 1
    } else if (ch === '#' && word === null) {
      const stop = line.indexOf('\n', i)
      i = stop < 0 ? n : stop
    } else if (ch === '$' && line[i + 1] === '(') {
      close()
      i += 2
    } else if (';&|()`'.includes(ch)) {
      close()
      i += 1
    } else if (ch === '<' || ch === '>') {
      // A redirection: its target is no argument, and a descriptor before it (`2>`) neither.
      if (word !== null && /^\d+$/.test(word)) word = null
      else end()
      if (line.startsWith('<<<', i)) {
        i += 3
        target = true
      } else if (line.startsWith('<<', i)) {
        i += 2
        const tabs = line[i] === '-'
        if (tabs) i += 1
        const found = /^[ \t]*(['"]?)([^\s;&|()<>'"]+)\1/.exec(line.slice(i))
        if (found) {
          heredocs.push({ word: found[2], tabs })
          i += found[0].length
        }
      } else {
        i += 1
        while (i < n && '>&|'.includes(line[i])) i += 1
        target = true
      }
    } else {
      word = (word ?? '') + ch
      i += 1
    }
  }
  close()
  return out
}

/** `words` past the assignments and prefix commands before the command they run. */
function command(words) {
  let i = 0
  for (;;) {
    while (i < words.length && ASSIGNMENT.test(words[i])) i += 1
    if (i >= words.length) return []
    const valued = PREFIXES.get(basename(words[i]))
    if (valued === undefined) return words.slice(i)
    const name = basename(words[i])
    i += 1
    while (i < words.length && words[i].startsWith('-') && words[i] !== '-') {
      if (words[i] === '--') {
        i += 1
        break
      }
      i += valued.includes(words[i]) ? 2 : 1
    }
    if (name === 'timeout') i += 1 // its duration
  }
}

/** The command string a shell's `-c` runs, or undefined when it is given none. */
function shellString(words) {
  let given = false
  for (let i = 1; i < words.length; i += 1) {
    const word = words[i]
    if (word === '--') return given ? words[i + 1] : undefined
    if (word.startsWith('--')) continue
    if (/^[-+][A-Za-z]+$/.test(word)) {
      if (word[0] === '-' && word.includes('c')) given = true
      if (/[oO]$/.test(word)) i += 1 // `-o pipefail`: the option's name
      continue
    }
    return given ? word : undefined
  }
  return undefined
}

/** Each git invocation in `line`: what follows `git`. */
function gitCalls(line, depth = 0) {
  const calls = []
  for (const words of segments(line)) {
    const run = command(words)
    if (!run.length) continue
    const name = basename(run[0])
    if (SHELLS.has(name) && depth < DEPTH) {
      const inner = shellString(run)
      if (inner !== undefined) calls.push(...gitCalls(inner, depth + 1))
    } else if (name === 'eval' && depth < DEPTH) {
      calls.push(...gitCalls(run.slice(1).join(' '), depth + 1))
    } else if (name === 'git') {
      calls.push(run.slice(1))
    }
  }
  return calls
}

/** A subcommand's words split as git's option parser reads them: its options (a cluster of
 * short ones apart, each with its value when `valued` names it), the words before `--`, and
 * after it. */
function split(words, valued) {
  const options = new Set()
  const before = []
  const after = []
  let dashdash = false
  for (let i = 0; i < words.length; i += 1) {
    const word = words[i]
    if (dashdash) after.push(word)
    else if (word === '--') dashdash = true
    else if (word.startsWith('--')) {
      const name = word.split('=', 1)[0]
      options.add(name)
      if (valued.has(name) && !word.includes('=')) i += 1
    } else if (word.startsWith('-') && word !== '-') {
      for (let k = 1; k < word.length; k += 1) {
        const name = `-${word[k]}`
        options.add(name)
        if (valued.has(name)) {
          if (k === word.length - 1) i += 1
          break
        }
      }
    } else {
      before.push(word)
    }
  }
  return { options, before, after, dashdash }
}

/** Whether pathspec `spec`, from folder `dir`, names more than one file: the tree, a folder,
 * a pattern or a magic pathspec. */
function wide(spec, dir) {
  if (spec.startsWith(':') || /[*?[]/.test(spec) || spec.endsWith('/')) return true
  try {
    return statSync(resolve(dir, spec)).isDirectory()
  } catch {
    return false
  }
}

const exists = (spec, dir) => {
  try {
    statSync(resolve(dir, spec))
    return true
  } catch {
    return false
  }
}

const has = (options, ...names) => names.some(name => options.has(name))

function stash(words) {
  const first = words[0]
  if (first === undefined) return 'git stash'
  if (first === 'push' || first === 'save') return `git stash ${first}`
  if (first.startsWith('-') && first !== '-h' && first !== '--help') return `git stash ${first}`
  return ''
}

function checkout(words, dir) {
  const { options, before, after, dashdash } = split(words, new Set(['-b', '-B', '--orphan', '--conflict',
    '--pathspec-from-file']))
  // A conflict's side, a file list or a patch: never the tree wholesale.
  if (has(options, '--ours', '--theirs', '--pathspec-from-file', '-p', '--patch')) return ''
  const branching = has(options, '-b', '-B', '--orphan')
  let ref
  let paths = []
  if (dashdash) [ref, paths] = [before[0], after]
  else if (branching || before.length > 1) [ref, paths] = [before[0], before.slice(1)]
  else if (before.length === 1 && (exists(before[0], dir) || wide(before[0], dir))) paths = before
  else ref = before[0]
  if (paths.length) {
    const spec = paths.find(path => wide(path, dir))
    return spec === undefined ? '' : `git checkout ${ref === undefined ? '' : `${ref} `}-- ${spec}`
  }
  if (ref !== undefined) return branching ? `git checkout ${words.join(' ')}` : `git checkout ${ref}`
  return has(options, '-f', '--force') ? 'git checkout --force' : ''
}

function switchTo(words) {
  const { options, before, after } = split(words, new Set(['-c', '-C', '--create', '--force-create',
    '--orphan', '--conflict']))
  if (options.has('--orphan')) return 'git switch --orphan'
  const target = [...before, ...after][0]
  if (target !== undefined) return `git switch ${target}`
  return has(options, '-f', '--force', '--discard-changes') ? 'git switch --discard-changes' : ''
}

function reset(words) {
  for (const word of words) {
    if (word === '--') break
    if (word === '--hard' || word === '--keep' || word === '--merge') return `git reset ${word}`
  }
  return ''
}

function restore(words, dir) {
  const { options, before, after } = split(words, new Set(['-s', '--source', '--conflict',
    '--pathspec-from-file']))
  if (has(options, '--ours', '--theirs', '--pathspec-from-file', '-p', '--patch')) return ''
  // The index alone: the working tree, the answer, is not touched.
  if (has(options, '-S', '--staged') && !has(options, '-W', '--worktree')) return ''
  const spec = [...before, ...after].find(path => wide(path, dir))
  return spec === undefined ? '' : `git restore ${spec}`
}

function clean(words, dir) {
  const { options, before, after } = split(words, new Set(['-e', '--exclude']))
  // Not forced, a dry run, or only ignored files (`-X`): none of the attempt goes.
  if (!has(options, '-f', '--force') || has(options, '-n', '--dry-run', '-X')) return ''
  const paths = [...before, ...after]
  if (!paths.length) return 'git clean -f'
  const spec = paths.find(path => wide(path, dir))
  return spec === undefined ? '' : `git clean -f ${spec}`
}

/** What git invocation `words` (after `git`), run from `dir`, would do to the working
 * tree that this guard refuses, as a short command; '' when nothing. */
function swaps(words, dir) {
  let i = 0
  while (i < words.length && words[i].startsWith('-')) {
    if (words[i] === '-C' && words[i + 1] !== undefined) dir = resolve(dir, words[i + 1])
    i += GIT_VALUED.has(words[i]) ? 2 : 1
  }
  const rest = words.slice(i + 1)
  switch (words[i]) {
    case 'stash': return stash(rest)
    case 'checkout': return checkout(rest, dir)
    case 'switch': return switchTo(rest)
    case 'reset': return reset(rest)
    case 'restore': return restore(rest, dir)
    case 'clean': return clean(rest, dir)
    default: return ''
  }
}

/** Why shell command line `line`, run from folder `dir` in the clone, is refused; undefined
 * when it is not. */
export function refusal(line, dir) {
  for (const words of gitCalls(String(line))) {
    const found = swaps(words, dir)
    if (found) {
      return `refactory: \`${found}\` is refused in your workspace, whose working tree is your `
        + 'answer: set aside, the attempt is lost if the session stops, and the run\'s check '
        + 'compares with the base itself, so run only the tests of the code you touched (a '
        + 'named file can still be restored: `git checkout -- <file>`).'
    }
  }
  return undefined
}

export function apply(ctx, config) {
  const workspace = config?.workspace
  if (!workspace) throw new Error('refactory-attempt-guard: no workspace')
  ctx.tools.guard((exec) => {
    const args = exec.arguments ?? {}
    if (exec.name !== 'bash' || typeof args.command !== 'string') return undefined
    const cwd = exec.agent?.session?.header?.cwd ?? workspace
    const dir = typeof args.workdir === 'string' && args.workdir ? resolve(cwd, args.workdir) : cwd
    return refusal(args.command, dir)
  })
}
