/** The quiet-command plugin through DSH's own pieces (`test_builder_inactivity.py`).
 *
 * The overlay `workers.write_patch` writes composes onto DSH's base and headless profiles;
 * its `refactory-quiet-commands` plugin, through a real AgentLoop and a scripted model,
 * runs each call of DSH's real `bash` tool (`dsh-tool-bash` over the local executor, with
 * the overlay's own bash configuration) under the guard. The scripted model calls `bash`
 * once per command in the request; reported are the result each call returned, how long
 * it took, and the command a later hook (`tools/post-execute`) saw, which must be the one
 * the model wrote. An overlay that also inserts `refactory-attempt-guard` gets that guard
 * too (`test_attempt_guard.py`).
 */
import assert from 'node:assert/strict'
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
const load = async name => { const mod = await import(pathToFileURL(join(packagePath(`@deepseek-ai+${name}@`, `@deepseek-ai/${name}`), 'lib/index.js')).href); return mod.default ?? mod }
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
const configOf = id => entries.find(row => row.id === id)?.config ?? {}
await ctx.plugin(await load('dsh-subprocess-local'), {})
// DSH 0.2.2's bash tool also needs the working-directory service dsh-base mounts.
testkit.provideWorkingDirectoryFixture(ctx, request.cwd)
await ctx.plugin(await load('dsh-shell-env'), { dshHome: join(request.cwd, '.dsh-home'), ...configOf('shell-env') })
await ctx.plugin(await load('dsh-bash-local'), { cwd: request.cwd, ...configOf('bash-sandbox') })
await ctx.plugin(await load('dsh-tool-bash'), configOf('tool-bash'))
const plugin = await import(pathToFileURL(quietRow.name).href)
plugin.apply(ctx, quietRow.config)
// The attempt guard too, when the overlay inserts it (`test_attempt_guard.py`).
const guardRow = entries.find(row => row.id === 'refactory-attempt-guard')
if (guardRow) (await import(pathToFileURL(guardRow.name).href)).apply(ctx, guardRow.config)
const started = new Map()
const results = []
ctx.on('tools/pre-execute', (exec, next) => { started.set(exec.callId, Date.now()); return next() })
ctx.on('tools/post-execute', (exec, result, next) => {
  results.push({ seen: exec.arguments.command, elapsed_ms: Date.now() - started.get(exec.callId),
    text: result.content.map(block => block.text ?? '').join('') })
  return next()
})
let requests = 0
class ScriptedAdapter extends LlmAdapter {
  providerInfo(provider) { return { id: provider, name: 'Scripted provider' } }
  async listModels() { return [] }
  async resolveModel(provider, model) { return { provider, id: model, name: model } }
  async *stream() {
    const command = request.commands[requests++]
    if (command !== undefined) {
      const block = { type: 'tool-call', id: `call-${requests}`, name: 'bash',
        arguments: JSON.stringify({ command, description: 'Run the scripted command' }) }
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
  handle.followup(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'go' }] }))
  await handle.whenIdle()
  console.log(JSON.stringify({ config: quietRow.config, results }))
} finally {
  handle.cancel({ kind: 'disposed' })
}
