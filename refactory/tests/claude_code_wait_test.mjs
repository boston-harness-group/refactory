/** The patched Claude Code adapter's tool hook keeps a waiting command of a sealed
 * session in the foreground for the route's whole Bash timeout, whatever the call named.
 * Runs sealedToolUse itself; no product or model starts. */
import { lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join, resolve } from 'node:path'
import vm from 'node:vm'
import assert from 'node:assert/strict'

const root = process.argv[2]
const source = readFileSync(resolve(root, 'node_modules/@deepseek-ai/dsh-subagent-claude-code/lib/index.js'), 'utf8')
const part = name => {
  const start = source.indexOf(`function ${name}(`)
  assert.ok(start >= 0, `${name} is in the adapter`)
  return source.slice(start, source.indexOf('\n/**', start))
}
const scope = { basename, join, lstatSync, readdirSync }
vm.createContext(scope)
vm.runInContext(part('shellQuote') + '\n' + part('sealedOwn') + '\n' + part('sealedProject') + '\n' + part('sealedToolUse'), scope)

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
const told = { configDir: '/home/.claude', project: '/home/.claude/projects/-ws', temporary: '/tmp/claude-1/-ws', sessionId: 'abc-1' }
assert.equal(bash({ command: 'ls' }, told).updatedInput.command,
  "'/seal/run' '--root' '/ws' '--own-read' '/home/.claude/projects/-ws/abc-1/tool-results' '--' '/bin/bash' '-c' 'ls'")
assert.equal(bash({ command: 'ls' }, { ...told, sessionId: '../other' }).updatedInput.command, under('ls'))
// Claude Code cuts a long working directory's name and adds a hash: the folder is the
// one that holds the session, found by its id, not the one the name would give.
const home = mkdtempSync(join(tmpdir(), 'cc-wait-'))
try {
  const cut = join(home, 'projects', '-a-very-long-workspace-pa-1a2b3c')
  mkdirSync(join(home, 'projects', '-another'), { recursive: true })
  mkdirSync(cut, { recursive: true })
  const long = { ...told, configDir: home, project: join(home, 'projects', '-a-very-long-workspace-path') }
  // Before the session has written anything: the name from the working directory.
  assert.ok(bash({ command: 'ls' }, long).updatedInput.command.includes(`'${long.project}/abc-1/tool-results'`))
  writeFileSync(join(cut, 'abc-1.jsonl'), '{}')
  writeFileSync(join(home, 'projects', '-another', 'abc-2.jsonl'), '{}')
  assert.ok(bash({ command: 'ls' }, long).updatedInput.command.includes(`'--own-read' '${cut}/abc-1/tool-results' '--'`))
  // Two folders hold the id: the one cut from this working directory's name is the one,
  // whichever is listed first; and a session folder that is a link is not followed.
  for (const name of ['-0-listed-first', '-zz-listed-last']) {
    mkdirSync(join(home, 'projects', name), { recursive: true })
    writeFileSync(join(home, 'projects', name, 'abc-1.jsonl'), '{}')
  }
  assert.ok(bash({ command: 'ls' }, long).updatedInput.command.includes(`'--own-read' '${cut}/abc-1/tool-results' '--'`))
  const linked = { ...long, sessionId: 'abc-9' }
  symlinkSync(cut, join(home, 'projects', '-another', 'abc-9'))
  assert.ok(bash({ command: 'ls' }, linked).updatedInput.command.includes(`'${long.project}/abc-9/tool-results'`))
} finally {
  rmSync(home, { recursive: true, force: true })
}
console.log('ok')
