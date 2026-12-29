/** The run fence through DSH's own pieces (`test_run_confine.py`).
 *
 * fence: the generated overlay composes onto DSH's base and headless profiles with the run
 *   fence; through a real AgentLoop and a scripted model, each scripted call is executed or
 *   refused as the fence says, and every call is logged.
 * provider: DSH's local sandbox provider (its own runner chain: bubblewrap, else Landlock)
 *   confines a shell command under `workspace-write` rooted at the run, as a confined
 *   agent's bash is; the command runs and its outcome is reported.
 */
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { readFileSync, readdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, requestPath, mode] = process.argv.slice(2)
const request = JSON.parse(readFileSync(requestPath, 'utf8'))
const packagePath = (prefix, packageName) => {
  const folder = readdirSync(join(root, 'node_modules/.pnpm')).find(name => name.startsWith(prefix))
  assert.ok(folder, `missing installed package ${prefix}`)
  return join(root, 'node_modules/.pnpm', folder, 'node_modules', packageName)
}

if (mode === 'provider') {
  // The provider DSH itself loads (its base resolves the plugin), not whichever copy of it
  // the virtual store lists first: a stale, unpatched one may sit beside it.
  const project = createRequire(join(root, 'package.json'))
  const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
  const lib = createRequire(installed.resolve('@deepseek-ai/dsh-base/package.json')).resolve('@deepseek-ai/dsh-sandbox-local')
  const { Context } = createRequire(lib)('@deepseek-ai/cordis')
  const { LocalSandboxProvider } = await import(pathToFileURL(lib).href)
  // `config`: the sandbox row refactory writes for DSH (`workers.write_patch`), as is.
  // DSH's loader applies the provider's own schema (its defaults) to a row's config.
  const provider = new LocalSandboxProvider(new Context(), request.config ? LocalSandboxProvider.Config(request.config) : {
    runnerCommand: request.runner ?? [],
    runnerFailureSignatures: request.runner ? ['refactory-shield:'] : [], probeTimeoutMs: 5000 })
  const results = []
  for (const command of request.commands) {
    const wrapped = await provider.confine(['bash', '-c', command],
      { mode: 'workspace-write', workspaceRoot: request.run })
    // A row that names denial words the installed provider drops is refactory's patch of
    // it not applied: said, never left to read as no denial at all.
    const asked = request.config?.runnerDenialSignatures ?? []
    const missing = asked.filter(signature => !wrapped.denialSignatures.includes(signature))
    if (missing.length > 0) {
      throw new Error(`the DSH sandbox provider at ${lib} drops runnerDenialSignatures (${missing.join(', ')}): ` +
        'refactory\'s patch of @deepseek-ai/dsh-sandbox-local is not applied; reinstall with `pnpm install --force`')
    }
    if (request.dry) {
      // What DSH reads a failed command's errors by, without running it.
      results.push({ command, denialSignatures: wrapped.denialSignatures,
        failureSignatures: wrapped.runnerFailureRules.flatMap(rule => rule.fatalSignatures ?? []) })
      continue
    }
    const done = spawnSync(wrapped.argv[0], wrapped.argv.slice(1),
      { cwd: request.run, encoding: 'utf8', env: Object.fromEntries(Object.entries(
        { ...process.env, ...request.env }).filter(([, value]) => value !== null && value !== undefined)) })
    results.push({ command, status: done.status, stdout: done.stdout, stderr: done.stderr })
  }
  console.log(JSON.stringify({ results }))
} else {
  const project = createRequire(join(root, 'package.json'))
  const installed = createRequire(project.resolve('@deepseek-ai/dsh/package.json'))
  const boot = await import(pathToFileURL(installed.resolve('@deepseek-ai/dsh-app-boot')).href)
  const base = join(dirname(installed.resolve('@deepseek-ai/dsh-base/package.json')), 'cordis.patch.yml')
  const headless = join(dirname(installed.resolve('@deepseek-ai/dsh-headless/package.json')), 'cordis.patch.yml')
  const patch = JSON.parse(readFileSync(request.patch, 'utf8'))
  const entries = boot.composeEntries([boot.loadOverlayPatches('test-base', base),
    boot.loadOverlayPatches('test-headless', headless), patch])
  const fenceRow = entries.find(row => row.id === 'refactory-run-fence')
  assert.ok(fenceRow, 'generated overlay omitted the run fence')
  const policy = entries.find(row => row.id === 'sandbox-policy')
  const approval = entries.find(row => row.id === 'approval')

  const { Context } = installed('@deepseek-ai/cordis')
  const testkit = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-agent-loop-testkit@', '@deepseek-ai/dsh-agent-loop-testkit'), 'lib/index.js')).href)
  const { LlmAdapter, createUserMessage } = await import(pathToFileURL(join(packagePath('@deepseek-ai+dsh-llm@', '@deepseek-ai/dsh-llm'), 'lib/index.js')).href)
  const ctx = new Context()
  await testkit.mountAgentLoopTestDependencies(ctx)
  const executed = []
  const tool = (name) => ({
    name, description: `test ${name}`,
    parameters: { type: 'object', properties: {
      file_path: { type: 'string' }, path: { type: 'string' }, pattern: { type: 'string' },
      command: { type: 'string' }, content: { type: 'string' },
      sandbox_permissions: { type: 'string' }, justification: { type: 'string' } } },
    output: { schema: { type: 'string' }, render: value => [{ type: 'text', text: value }] },
    async execute(args) { executed.push([name, args]); return 'executed' },
  })
  for (const name of ['read', 'glob', 'grep', 'write', 'bash']) ctx.tools.register(tool(name))
  const plugin = await import(pathToFileURL(fenceRow.name).href)
  plugin.apply(ctx, fenceRow.config)
  let requests = 0
  class ScriptedAdapter extends LlmAdapter {
    providerInfo(provider) { return { id: provider, name: 'Scripted provider' } }
    async listModels() { return [] }
    async resolveModel(provider, model) { return { provider, id: model, name: model } }
    async *stream() {
      const call = request.calls[requests++]
      if (call) {
        const block = { type: 'tool-call', id: `call-${requests}`, name: call[0],
          arguments: JSON.stringify(call[1]) }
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
  const handle = await harness.create('run-fence-test', { provider: 'scripted', model: 'scripted-model' },
    { cwd: request.cwd })
  try {
    handle.followup(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'go' }] }))
    await handle.whenIdle()
    console.log(JSON.stringify({ executed, requests, policy: policy?.config ?? null,
      approval: approval?.config ?? null }))
  } finally {
    handle.cancel({ kind: 'disposed' })
  }
}
