/** The worker observer under a token limit, through DSH's own subagent registry.
 *
 * argv: <repo root> <request.json>. The request names the observer, its receipt and
 * budget ledger, and optionally `external` ({when: "before"|"after", name}): an
 * out-of-process (start-only) provider registered before or after the observer loads. Mounted are
 * DSH's real `dsh-subagent` runtime with dsh-base's in-process `spawn` and `fork`
 * providers, and a real AgentLoop whose scripted model answers one text turn reporting
 * 7 tokens. Printed: the turn's error (or null), whether the model was called, and the
 * observer's receipt. The process exits 2 if the turn does not settle in 20 s.
 */
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, requestPath] = process.argv.slice(2)
const request = JSON.parse(readFileSync(requestPath, 'utf8'))
const packagePath = (prefix, packageName) => {
  const folder = readdirSync(join(root, 'node_modules/.pnpm')).find(name => name.startsWith(prefix))
  assert.ok(folder, `missing installed package ${prefix}`)
  return join(root, 'node_modules/.pnpm', folder, 'node_modules', packageName)
}
const load = async name => {
  const mod = await import(pathToFileURL(join(packagePath(`@deepseek-ai+${name}@`, `@deepseek-ai/${name}`), 'lib/index.js')).href)
  return mod.default ?? mod
}
const project = createRequire(join(root, 'package.json'))
const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
const { Context } = installed('@deepseek-ai/cordis')
const testkit = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-agent-loop-testkit@', '@deepseek-ai/dsh-agent-loop-testkit'), 'lib/index.js')).href)
const { LlmAdapter, createUserMessage } = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-llm@', '@deepseek-ai/dsh-llm'), 'lib/index.js')).href)

process.env.REFACTORY_WORKER_RECEIPT = request.receipt
process.env.REFACTORY_BUDGET_LEDGER = request.ledger
const ctx = new Context()
await testkit.mountAgentLoopTestDependencies(ctx, { workingDirectory: true })
await ctx.plugin(await load('dsh-subagent'), {})
await ctx.plugin(await load('dsh-subagent-spawn-in-process'), { providerName: 'spawn' })
await ctx.plugin(await load('dsh-subagent-fork-in-process'), { providerName: 'fork' })
const external = () => ctx.inject(['subagents'], inner => {
  inner.subagents.registerProvider({ name: request.external.name, capabilities: {}, inheritsParentContext: false,
    start: async () => { throw new Error('the remote provider is never started here') } })
})
if (request.external?.when === 'before') external()
await ctx.plugin(await import(pathToFileURL(request.observer).href))
if (request.external?.when === 'after') external()

let called = false
class ScriptedAdapter extends LlmAdapter {
  providerInfo(provider) { return { id: provider, name: 'Scripted provider' } }
  async listModels() { return [] }
  async resolveModel(provider, model) { return { provider, id: model, name: model } }
  async *stream() {
    called = true
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text: 'done' }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: 'done' } }
    yield { type: 'usage', usage: { inputTokens: 5, outputTokens: 2, totalTokens: 7 } }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}
ctx.llm.registerAdapter(['scripted'], new ScriptedAdapter())
const harness = await testkit.mountAgentLoopTestHarness(ctx)
const handle = await harness.create('observer-budget-test', { provider: 'scripted', model: 'scripted-model' },
  { cwd: request.cwd })
let error = null
ctx.on('agent/error', ({ error: failure }) => { error ??= failure instanceof Error ? failure.message : String(failure) })
const timer = setTimeout(() => { console.log(JSON.stringify({ settled: false, called })); process.exit(2) }, 20000)
try {
  handle.followup(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'go' }] }))
  await handle.whenIdle()
  clearTimeout(timer)
  console.log(JSON.stringify({ settled: true, error, called, receipt: JSON.parse(readFileSync(request.receipt, 'utf8')) }))
} finally {
  handle.cancel({ kind: 'disposed' })
}
process.exit(0)
