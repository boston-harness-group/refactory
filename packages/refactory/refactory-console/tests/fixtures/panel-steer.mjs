/**
 * One panel steer, through the GUI's own request path below the browser.
 *
 * The panel calls the Host's `refactoryConsole.steer(request)` over Typert Remote; this
 * runs that same service (the built package, `pnpm run build`) over the real local
 * subprocess runtime, so the request goes through the argv the service builds, the real
 * `refactory_dsh.console`, the reply reader and the run's own runtime. It prints the
 * `RefactorySteering` answer the panel would draw, or `{ "error": { code, message } }`.
 *
 *   node panel-steer.mjs <repo root> '<RefactorySteerRequest as JSON>'
 *
 * The caller's environment reaches the console (its model route, its homes), as the
 * Host's own environment does.
 */
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [repoRoot, requestJson] = process.argv.slice(2)
if (repoRoot === undefined || requestJson === undefined) {
  throw new Error("usage: node panel-steer.mjs <repo root> '<request JSON>'")
}
const here = join(repoRoot, 'packages', 'refactory', 'refactory-console')
const require = createRequire(join(here, 'package.json'))
const load = async (name) => import(pathToFileURL(require.resolve(name)).href)
const { Context } = await load('@deepseek-ai/cordis')
const { default: LocalSubprocessRuntime } = await load('@deepseek-ai/dsh-subprocess-local')
const { remoteErrorOf } = await load('@deepseek-ai/dsh-typert-protocol')
const { RefactoryConsole } = await import(pathToFileURL(join(here, 'lib', 'index.js')).href)

const ctx = new Context()
await ctx.plugin(LocalSubprocessRuntime)
ctx.provide('typert', {})
await ctx.plugin(RefactoryConsole, {
  repoRoot, pythonBin: join(repoRoot, '.venv', 'bin'), timeoutMs: 600_000, collectBytes: 8 * 1024 * 1024,
})
let answer
try {
  answer = await ctx.refactoryConsole.steer(JSON.parse(requestJson), new AbortController().signal)
} catch (error) {
  const failure = remoteErrorOf(error)
  answer = { error: failure === undefined ? { code: 'defect', message: String(error) } : { code: failure.code, message: failure.message } }
}
process.stdout.write(`${JSON.stringify(answer)}\n`)
await ctx.fiber.dispose()
process.exit(0)
