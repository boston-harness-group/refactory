/** A shell command that prints nothing for the session's inactivity limit is stopped.
 *
 * Every `bash` call of a node session runs under `quiet_guard.py` (`workers.write_patch`
 * inserts this plugin with the session's own limit as `windowS`). The guard relays the
 * command's output; once the command has printed nothing for `windowS` it stops it and
 * says why in the output, so the agent can narrow it. A command that keeps printing runs
 * on. The model's arguments are swapped for the call only: its transcript and the tool
 * card keep the command it wrote.
 */
export const name = 'refactory-quiet-commands'
export const inject = ['tools']

const quote = text => `'${String(text).replaceAll("'", `'\\''`)}'`

/** The command the bash tool runs instead of `command`. */
export function guarded(config, command) {
  return `exec ${quote(config.python)} -I ${quote(config.guard)} ${Number(config.windowS)} -- `
    + `bash -c ${quote(command)}`
}

export function apply(ctx, config) {
  if (!config?.python || !config?.guard || !(Number(config.windowS) > 0)) {
    throw new Error('refactory-quiet-commands: python, guard and a positive windowS are required')
  }
  ctx.on('tools/execute', async (exec, next) => {
    const args = exec.arguments
    if (exec.name !== 'bash' || typeof args?.command !== 'string' || args.run_in_background === true) {
      return next()
    }
    exec.arguments = { ...args, command: guarded(config, args.command) }
    try {
      return await next()
    } finally {
      exec.arguments = args
    }
  })
}
