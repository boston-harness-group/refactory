/** The quiet-command plugin through DSH's own pieces (`test_builder_inactivity.py`).
 *
 * The overlay `workers.write_patch` writes composes onto DSH's base and headless profiles;
 * its `refactory-quiet-commands` plugin, through a real AgentLoop and a scripted model,
 * runs each `bash` call under the guard. The `bash` here runs `bash -c` as DSH's local
 * executor does and returns what it printed; the scripted model calls it once per command
 * in the request and the result each call returned is reported, with what the tool was
 * given and how long it took.
 */
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { readFileSync, readdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, requestPath] = process.argv.slice(2)
const request = JSON.parse(readFileSync(requestPath, 'utf8'))
const packagePath = (prefix, packageName) => {
  const folder = readdirSync(join(root, 'node_modules/.pnpm')).find(name => name.startsWith(prefix))
  assert.ok(folder, `missing installed package ${prefix}`)
  return join(root, 'node_modules/.pnpm', folder, 'node_modules', packageName)
}
const project = createRequire(join(root, 'package.json'))
const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
const boot = await import(pathToFileURL(installed.resolve('@deepseek-ai/dsh-app-boot')).href)
const base = join(dirname(installed.resolve('@deepseek-ai/dsh-base/package.json')), 'cordis.patch.yml')
const headless = join(dirname(installed.resolve('@deepseek-ai/dsh-headless/package.json')), 'cordis.patch.yml')
const entries = boot.composeEntries([boot.loadOverlayPatches('test-base', base),
  boot.loadOverlayPatches('test-headless', headless), JSON.parse(readFileSync(request.patch, 'utf8'))])
const quietRow = entries.find(row => row.id === 'refactory-quiet-commands')
assert.ok(quietRow, 'generated overlay omitted the quiet-command plugin')

const { Context } = installed('@deepseek-ai/cordis')
const testkit = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-agent-loop-testkit@', '@deepseek-ai/dsh-agent-loop-testkit'), 'lib/index.js')).href)
const { LlmAdapter, createUserMessage } = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-llm@', '@deepseek-ai/dsh-llm'), 'lib/index.js')).href)
const ctx = new Context()
await testkit.mountAgentLoopTestDependencies(ctx)
const given = []
const results = []
ctx.tools.register({
  name: 'bash', description: 'test bash',
  parameters: { type: 'object', properties: { command: { type: 'string' } } },
  output: { schema: { type: 'string' }, render: value => [{ type: 'text', text: value }] },
  async execute(args) {
    given.push(args.command)
    const started = Date.now()
    const child = spawn('bash', ['-c', args.command], { cwd: request.cwd, detached: true, stdio: ['ignore', 'pipe', 'pipe'] })
    let text = ''
    child.stdout.on('data', chunk => { text += chunk })
    child.stderr.on('data', chunk => { text += chunk })
    const code = await new Promise(done => child.on('close', status => done(status)))
    results.push({ text, code, elapsed_ms: Date.now() - started })
    return `${text}[exit code: ${code}]`
  },
})
const plugin = await import(pathToFileURL(quietRow.name).href)
plugin.apply(ctx, quietRow.config)
let requests = 0
class ScriptedAdapter extends LlmAdapter {
  providerInfo(provider) { return { id: provider, name: 'Scripted provider' } }
  async listModels() { return [] }
  async resolveModel(provider, model) { return { provider, id: model, name: model } }
  async *stream() {
    const command = request.commands[requests++]
    if (command !== undefined) {
      const block = { type: 'tool-call', id: `call-${requests}`, name: 'bash',
        arguments: JSON.stringify({ command }) }
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'block-end', index: 0, block }
      yield { type: 'finish', reason: { kind: 'stop' } }
      return
    }
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text: 'done' }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: 'done' } }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}
ctx.llm.registerAdapter(['scripted'], new ScriptedAdapter())
const harness = await testkit.mountAgentLoopTestHarness(ctx)
const handle = await harness.create('quiet-commands-test', { provider: 'scripted', model: 'scripted-model' },
  { cwd: request.cwd })
try {
  handle.followup(createUserMessage({ content: [{ type: 'text', text: 'go' }] }))
  await handle.whenIdle()
  console.log(JSON.stringify({ config: quietRow.config, given, results }))
} finally {
  handle.cancel({ kind: 'disposed' })
}
