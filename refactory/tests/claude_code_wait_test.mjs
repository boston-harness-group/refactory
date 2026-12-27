/** The patched Claude Code adapter's tool hook keeps a waiting command of a sealed
 * session in the foreground for the route's whole Bash timeout, whatever the call named.
 * Runs sealedToolUse itself; no product or model starts. */
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import vm from 'node:vm'
import assert from 'node:assert/strict'

const root = process.argv[2]
const source = readFileSync(resolve(root, 'node_modules/@deepseek-ai/dsh-subagent-claude-code/lib/index.js'), 'utf8')
const part = name => {
  const start = source.indexOf(`function ${name}(`)
  assert.ok(start >= 0, `${name} is in the adapter`)
  return source.slice(start, source.indexOf('\n/**', start))
}
const scope = { join }
vm.createContext(scope)
vm.runInContext(part('shellQuote') + '\n' + part('sealedOwn') + '\n' + part('sealedToolUse'), scope)

const seal = (more = {}) => ({ tools: ['Read', 'Bash'], runner: ['/seal/run', '--root', '/ws'], root: '/ws', ...more })
const bash = (input, more) => scope.sealedToolUse({ tool_name: 'Bash', tool_input: input }, seal(more)).hookSpecificOutput
const waiting = { waitFor: ['refactory-try', 'refactory-run-step'], waitMs: 1900000 }
const under = command => `'/seal/run' '--root' '/ws' '--' '/bin/bash' '-c' '${command}'`

// A waiting command the call would cut off at 600 s, or put in the background: it waits
// the route's whole timeout, in the foreground. Named anywhere in the command line.
for (const command of ['refactory-try t1 t2', 'cd /ws && bin/refactory-run-step solve t1 | tail -5']) {
  const out = bash({ command, timeout: 600000, run_in_background: true, description: 'a try' }, waiting)
  assert.equal(out.permissionDecision, 'allow')
  assert.deepEqual({ ...out.updatedInput }, { command: under(command), timeout: 1900000, description: 'a try' })
}
// With no timeout named it is given the same.
assert.equal(bash({ command: 'refactory-try' }, waiting).updatedInput.timeout, 1900000)
// Any other command of that session keeps the call's own timeout and choice.
assert.deepEqual({ ...bash({ command: 'refactory-submit', timeout: 5000, run_in_background: true }, waiting).updatedInput },
  { command: under('refactory-submit'), timeout: 5000, run_in_background: true })
// A step with no waiting commands (a pipeline's step), or no Bash timeout: the call as given.
for (const more of [{}, { waitFor: [], waitMs: 60000 }, { waitFor: ['refactory-try'], waitMs: 0 }]) {
  assert.deepEqual({ ...bash({ command: 'refactory-try t1', timeout: 600000 }, more).updatedInput },
    { command: under('refactory-try t1'), timeout: 600000 })
}
// Once the session has an id, the runner is told its own tool-results folder (where
// Claude Code saves a large result), and no other folder of Claude Code's.
const told = { project: '/home/.claude/projects/-ws', temporary: '/tmp/claude-1/-ws', sessionId: 'abc-1' }
assert.equal(bash({ command: 'ls' }, told).updatedInput.command,
  "'/seal/run' '--root' '/ws' '--own-read' '/home/.claude/projects/-ws/abc-1/tool-results' '--' '/bin/bash' '-c' 'ls'")
assert.equal(bash({ command: 'ls' }, { ...told, sessionId: '../other' }).updatedInput.command, under('ls'))
console.log('ok')
