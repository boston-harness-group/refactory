/** The run fence: a built mode's agent reads no other run, and asks for no wider access.
 *
 * Inserted by `workers.write_patch` for an agent of a confined run (`run_confine`). DSH's
 * sandbox policy keeps its writes in its folder; this keeps its file tools out of the
 * folders of other runs, which the policy leaves readable:
 *
 * - a path (`file_path`, `path`) inside another run's folder is refused: a folder is a run's
 *   when its `.refactory` holds one of the run markers, and this run's own is allowed,
 *   wherever it sits;
 * - a `glob` or `grep` from a folder that holds this run is refused when it would sweep
 *   other runs: the folder is a run's, or a folder between it and this run holds another
 *   run beside it (d2_m3_1130_0941's agent searched the folder above its run and read the
 *   other runs' facts.json to find input paths). A run alone in its project may still
 *   search the project;
 * - a call asking for wider access (`sandbox_permissions`) is refused: the run's approval
 *   policy is `never` already, and this says why.
 *
 * The shell can still read other runs: that needs read confinement, later work. Every call
 * the fence sees is logged, one JSON line each, for create's self-check (`reach_scan`).
 */
import { appendFileSync, existsSync, mkdirSync, readdirSync, realpathSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path'

export const inject = ['tools']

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
  const log = config.log
  const isRun = dir => markers.some(name => existsSync(join(dir, '.refactory', name)))

  /** Another run a search from `root`, a folder holding this run, would sweep, if any. */
  const otherRun = (root) => {
    if (root !== run && isRun(root)) return root
    for (let dir = run; dir !== root; dir = dirname(dir)) {
      const parent = dirname(dir)
      if (parent === dir) break
      let entries = []
      try {
        entries = readdirSync(parent, { withFileTypes: true })
      } catch {
        continue
      }
      for (const entry of entries) {
        const path = join(parent, entry.name)
        if (entry.isDirectory() && path !== dir && isRun(path)) return path
      }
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

  const reason = (exec) => {
    const args = exec.arguments ?? {}
    if (args.sandbox_permissions !== undefined) {
      return 'refactory-run-fence: this agent works only in its run folder; wider access '
        + `(sandbox_permissions) is not granted to a mode create built. Work inside ${run}`
    }
    const cwd = exec.agent?.session?.header?.cwd ?? run
    for (const key of ['file_path', 'path']) {
      const raw = args[key]
      if (typeof raw !== 'string' || raw.trim() === '') continue
      const target = canonical(isAbsolute(raw) ? raw : resolve(cwd, raw))
      if (within(target, run)) continue
      if (within(run, target)) {
        const other = (exec.name === 'glob' || exec.name === 'grep') ? otherRun(target) : undefined
        if (other !== undefined) {
          return `refactory-run-fence: a search from ${target} reaches the folders of other runs `
            + `(${other}); search inside your run folder ${run}`
        }
        continue
      }
      for (let dir = target; ; dir = dirname(dir)) {
        if (isRun(dir)) {
          return `refactory-run-fence: ${raw} is inside another run's folder (${dir}); a mode `
            + `reads only its own run folder ${run} and the inputs it was given`
        }
        if (dirname(dir) === dir) break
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
  // What each call came back with, for a denial the sandbox reported.
  ctx.on('tools/result', (exec, result) => {
    const content = Array.isArray(result?.content) ? result.content : []
    const text = content.map(block => (typeof block?.text === 'string' ? block.text : '')).join('\n')
    if (text.includes('[sandbox: file access denied')) {
      record({ tool: exec.name, arguments: exec.arguments ?? {}, denied: text.slice(0, 2000) })
    }
  })
}
