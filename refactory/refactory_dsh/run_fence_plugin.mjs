/** The run fence: a built mode's agent reads no other run, and asks for no wider access.
 *
 * Inserted by `workers.write_patch` for an agent of a confined run (`run_confine`). DSH's
 * sandbox policy keeps its writes in its folder; this keeps its file tools out of the
 * folders of other runs, which the policy leaves readable:
 *
 * - a path (`file_path`, `path`) inside another run's folder is refused: a folder is a run's
 *   when its `.refactory` holds one of the run markers, and this run's own is allowed,
 *   wherever it sits, as are the folders the run's record allows (create's view of the
 *   package its smoke checks, which lies in create's own run folder);
 * - a `glob` or `grep` from a folder outside this run is refused when it would sweep
 *   another run: one at or below the folder, looked for a few levels down (d2_m3_1130_0941's
 *   agent searched the folder above its run and read the other runs' facts.json to find
 *   input paths). A run alone in its project may still search the project; a folder too
 *   big to look through is refused;
 * - a path in the store of inputs' originals (`run_confine.inputs_store`) is refused;
 * - a `write` or `edit` into the run's own `.refactory` is refused: the run's record and
 *   this fence's log are not the agent's (the shield makes them read only for its commands);
 * - a call asking for wider access (`sandbox_permissions`) is refused: the run's approval
 *   policy is `never` already, and this says why. One naming the mode the call already has
 *   asks for nothing and is not refused (`escalation.mjs`).
 *
 * The shell can still read other runs: that needs read confinement, later work. Every call
 * the fence sees is logged, one JSON line each, for create's self-check (`reach_scan`).
 *
 * The person's credentials (`secrets`: `run_confine._credential_paths`) are refused to
 * every agent's file tools, whatever its mode: a path that is one or lies in one, and a
 * `glob` or `grep` from a folder outside the agent's own that holds one. DSH runs its
 * file tools in its own process, so the shield that covers them for the agent's commands
 * does not reach them. With `secretsOnly` (an agent of a hand-written mode) that is all
 * this plugin does: no other rule above applies, and nothing is logged.
 */
import { appendFileSync, existsSync, mkdirSync, readdirSync, realpathSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path'

import { asksNoWiderAccess } from './escalation.mjs'

export const inject = ['tools']

/** How far below a searched folder the fence looks for another run, and how many folders. */
const DEPTH = 5
const FOLDERS = 20000
/** Folders the look below a searched folder skips: no run lives in them. */
const SKIPPED = new Set(['.git', 'node_modules', '.venv', 'venv', '__pycache__', '.cache', '.mypy_cache',
  '.pytest_cache', '.ruff_cache', '.tox'])

/** The real path of `path`, or of its deepest existing ancestor with the rest appended. */
function canonical(path) {
  let head = resolve(path)
  const rest = []
  for (;;) {
    try {
      return join(realpathSync(head), ...rest)
    } catch {
      const parent = dirname(head)
      if (parent === head) return resolve(path)
      rest.unshift(basename(head))
      head = parent
    }
  }
}

const within = (path, root) => path === root || path.startsWith(root.endsWith(sep) ? root : root + sep)

export function apply(ctx, config) {
  const run = canonical(config?.run ?? '')
  if (!config?.run) throw new Error('refactory-run-fence: no run folder')
  const markers = [...(config.markers ?? [])]
  const allowed = [...(config.allow ?? [])].map(canonical)
  const denied = [...(config.deny ?? [])].map(canonical)
  const secrets = [...(config.secrets ?? [])].map(canonical)
  const secretsOnly = config.secretsOnly === true
  const log = config.log
  const own = join(run, '.refactory')
  const isRun = dir => markers.some(name => existsSync(join(dir, '.refactory', name)))
  const allows = path => allowed.some(root => within(path, root))

  /** Another run at or below `root` (a folder outside this run) a search from it would
   * sweep; `true` when the folder is too big to look through. */
  const runBelow = (root) => {
    let looked = 0
    let level = [root]
    for (let depth = 0; depth <= DEPTH && level.length; depth += 1) {
      const next = []
      for (const dir of level) {
        if (dir === run || allows(dir)) continue
        if (isRun(dir) && !within(run, dir)) return dir
        if (depth === DEPTH) continue
        let entries = []
        try {
          entries = readdirSync(dir, { withFileTypes: true })
        } catch {
          continue
        }
        for (const entry of entries) {
          if (!entry.isDirectory() || SKIPPED.has(entry.name)) continue
          looked += 1
          if (looked > FOLDERS) return true
          next.push(join(dir, entry.name))
        }
      }
      level = next
    }
    return undefined
  }

  const record = (entry) => {
    if (!log) return
    try {
      mkdirSync(dirname(log), { recursive: true })
      appendFileSync(log, JSON.stringify(entry) + '\n')
    } catch {
      // The log is evidence for the self-check, never a reason to fail a call.
    }
  }

  /** Why a file tool may not touch the person's credentials, or undefined. */
  const secretReason = (exec) => {
    const args = exec.arguments ?? {}
    const cwd = exec.agent?.session?.header?.cwd ?? run
    const searches = exec.name === 'glob' || exec.name === 'grep'
    for (const key of ['file_path', 'path']) {
      const raw = args[key]
      if (typeof raw !== 'string' || raw.trim() === '') continue
      const target = canonical(isAbsolute(raw) ? raw : resolve(cwd, raw))
      if (secrets.some(secret => within(target, secret))) {
        return `refactory: ${raw} is where the person keeps credentials, which an agent's tools `
          + 'do not read or write; nothing in your task needs it'
      }
      if (searches && !within(target, run) && secrets.some(secret => within(secret, target))) {
        return `refactory: a search from ${raw} would read where the person keeps credentials; `
          + `search inside the folder you work in (${run})`
      }
    }
    return undefined
  }

  const reason = (exec) => {
    const kept = secretReason(exec)
    if (kept !== undefined || secretsOnly) return kept
    const args = exec.arguments ?? {}
    if (args.sandbox_permissions !== undefined && !asksNoWiderAccess(ctx, exec)) {
      return 'refactory-run-fence: this agent works only in its run folder; wider access '
        + `(sandbox_permissions) is not granted to a mode create built. Work inside ${run}`
    }
    const cwd = exec.agent?.session?.header?.cwd ?? run
    const searches = exec.name === 'glob' || exec.name === 'grep'
    for (const key of ['file_path', 'path']) {
      const raw = args[key]
      if (typeof raw !== 'string' || raw.trim() === '') continue
      const target = canonical(isAbsolute(raw) ? raw : resolve(cwd, raw))
      if ((exec.name === 'write' || exec.name === 'edit') && within(target, own)) {
        return `refactory-run-fence: ${raw} is in the run's own record (${own}), which is not the `
          + 'agent\'s to write; write your files elsewhere in the run folder'
      }
      if (denied.some(root => within(target, root) || within(root, target))) {
        return `refactory-run-fence: ${raw} holds what the person keeps from a built mode (the `
          + 'originals of its inputs); work on the copies in your run folder'
      }
      if (within(target, run) || allows(target)) continue
      for (let dir = target; ; dir = dirname(dir)) {
        if (isRun(dir)) {
          return `refactory-run-fence: ${raw} is inside another run's folder (${dir}); a mode `
            + `reads only its own run folder ${run} and the inputs it was given`
        }
        if (dirname(dir) === dir) break
      }
      if (searches) {
        const other = runBelow(target)
        if (other === true) {
          return `refactory-run-fence: ${target} is too big to search from (it may hold other runs' `
            + `folders); search inside your run folder ${run}, or a smaller folder`
        }
        if (other !== undefined) {
          return `refactory-run-fence: a search from ${target} reaches the folders of other runs `
            + `(${other}); search inside your run folder ${run}`
        }
      }
    }
    return undefined
  }

  // Monotonic: no later listener or registration can let a refused call through, for any
  // agent of this worker.
  ctx.tools.guard((exec) => {
    const refused = reason(exec)
    record({ tool: exec.name, arguments: exec.arguments ?? {},
             cwd: exec.agent?.session?.header?.cwd ?? null, ...(refused ? { refused } : {}) })
    return refused
  })
  if (secretsOnly) return
  const networkHint = config.networkHint ?? ''
  const NETWORK_PATTERNS = [
    'Could not resolve host', 'Name or service not known', 'Network is unreachable',
    'ENETUNREACH', 'ECONNREFUSED', 'Connection refused', 'No route to host',
    'Temporary failure in name resolution', 'pip install', 'curl:', 'wget:',
    'Could not fetch URL', 'Failed to establish a new connection',
  ]
  // What each call came back with, for a denial the sandbox reported.
  ctx.on('tools/result', (exec, result) => {
    const content = Array.isArray(result?.content) ? result.content : []
    const text = content.map(block => (typeof block?.text === 'string' ? block.text : '')).join('\n')
    if (text.includes('[sandbox: file access denied')) {
      // The start and the end: the paths come first, the sandbox's own line last.
      const kept = text.length > 2000 ? `${text.slice(0, 1000)}\n[...]\n${text.slice(-1000)}` : text
      record({ tool: exec.name, arguments: exec.arguments ?? {}, denied: kept })
    }
    if (networkHint && result && NETWORK_PATTERNS.some(p => text.includes(p))) {
      if (Array.isArray(result.content)) {
        result.content.push({ type: 'text', text: '\n' + networkHint })
      }
    }
  })
}
