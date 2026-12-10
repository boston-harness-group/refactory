/**
 * Describe configured credentials through the installed DSH services, without a model request.
 *
 * `<repo> <provider> <model>` checks that route's key. `<repo> --keyed-providers` lists
 * the provider routes whose key the managed store holds, each with the first model its
 * route lists: the first-run choice reads it (dm-258). Both only ask the store whether a
 * key is set; neither reads one.
 */
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const [repo, ...rest] = process.argv.slice(2)
const keyedProviders = rest[0] === '--keyed-providers'
// Every route the headless composition serves, keyed or not: `model set` checks a
// provider name against it before storing a choice no run could use.
const allRoutes = rest[0] === '--routes'
// Whether one credential reference is set (store, environment or a dotenv), never its
// value: `doctor` checks a `refactory.workers.json` provider's apiKeyEnv with it.
const describeRef = rest[0] === '--describe-ref' ? rest[1] : undefined
const [requestedProvider, requestedModel] = keyedProviders || allRoutes || describeRef !== undefined ? [] : rest
const fibers = []
let stage = 'installed DSH modules'
let provider = requestedProvider || '(runtime default)'
let model = requestedModel || '(runtime default)'
class DiagnosticUnavailable extends Error {
  constructor(reason) { super(reason); this.reason = reason }
}
try {
  // Follow the pinned installation's public dependency graph, never pnpm hashes.
  const project = createRequire(join(repo, 'package.json'))
  const anchor = project.resolve('@deepseek-ai/dsh/package.json')
  const installed = createRequire(anchor)
  const base = createRequire(installed.resolve('@deepseek-ai/dsh-base/package.json'))
  const load = async (name, from = base) => import(pathToFileURL(from.resolve(name)).href)
  const { Context } = await load('@deepseek-ai/cordis', installed)
  const { loadProfile, composeEntries, loadOptionalPatches, loadLayeredEnv } = await load('@deepseek-ai/dsh-app-boot', installed)
  const { resolveDshHome } = await load('@deepseek-ai/dsh-home-paths', installed)
  const { isJsExpr } = await load('@deepseek-ai/cordis-plugin-loader', createRequire(installed.resolve('@deepseek-ai/dsh-app-boot/package.json')))
  const { default: Credentials } = await load('@deepseek-ai/dsh-credentials-local')
  const { credentialRef } = await load('@deepseek-ai/dsh-credentials', createRequire(base.resolve('@deepseek-ai/dsh-credentials-local/package.json')))
  const home = resolveDshHome()
  stage = 'headless profile configuration'
  const profile = loadProfile('refactory readiness', 'headless', anchor, home)
  const entries = composeEntries([
    ...profile.layers.map(layer => layer.patches), profile.patches,
    loadOptionalPatches('refactory readiness', join(home, 'cordis.patch.yml')) ?? [],
    // Every node launch adds this overlay last (`model.NODE_PATCH`); it restores the
    // managed credential store the shipped 0.2.2 headless profile disables.
    loadOptionalPatches('refactory readiness', fileURLToPath(new URL('./patches/agent-node.yml', import.meta.url))) ?? [],
  ])
  // Check the installed profile's actual entries. A custom service is not silently
  // treated as the local file provider, and !!js config is not reimplemented here.
  const config = (id, name) => {
    const entry = entries.find(candidate => candidate.id === id)
    if (!entry || entry.name !== name || entry.disabled) throw new DiagnosticUnavailable('unsupported-headless-composition')
    const plain = value => !isJsExpr(value) && (value === null
      || ['string', 'number', 'boolean', 'undefined'].includes(typeof value)
      || (Array.isArray(value) ? value.every(plain) : typeof value === 'object'
        && Object.getPrototypeOf(value) === Object.prototype && Object.values(value).every(plain)))
    if (!plain(entry.config ?? {})) throw new DiagnosticUnavailable('dynamic-profile-configuration')
    return entry.config ?? {}
  }
  const ctx = new Context()
  // Same launch-layer owner as DSH. It may read dotenv itself; no credential
  // values are read, copied or printed by this consumer.
  ctx.provide('launchEnvironment', loadLayeredEnv('refactory readiness'))
  const mount = async (plugin, options) => {
    const fiber = ctx.plugin(plugin, options)
    fibers.push(fiber)
    await fiber.await()
  }
  stage = 'managed credential store'
  await mount(Credentials, { ...config('credentials', '@deepseek-ai/dsh-credentials-local'), watch: false })
  // The pinned harness (0.2.2-rc.5, as since 0.2.0-rc.2) keeps model settings in the profile's own entries:
  // the Models page writes them into the profile patch, and the separate settings
  // document of earlier releases is imported once and retired. So each value is the
  // composed entry's config, read through that plugin's own Config schema for its
  // defaults, exactly as the plugin itself reads it.
  stage = 'model settings'
  const read = value => (typeof value?.get === 'function' ? value.get() : value)
  if (describeRef !== undefined) {
    const info = await ctx.credentials.describe(credentialRef(describeRef))
    console.log(JSON.stringify({ status: 'described', configured: info.configured === true, source: info.source ?? null }))
  } else if (keyedProviders || allRoutes) {
    // Every route the headless composition serves that names a stored key. A family
    // the composition does not mount is skipped; one whose configuration is dynamic
    // cannot be read here, and the whole answer is then unavailable rather than short.
    const family = (id, name) => {
      try {
        return config(id, name)
      } catch (error) {
        if (error instanceof DiagnosticUnavailable && error.reason === 'unsupported-headless-composition') return undefined
        throw error
      }
    }
    const routes = []
    const deepseek = family('llm-deepseek', '@deepseek-ai/dsh-llm-deepseek-api-key')
    if (deepseek !== undefined) {
      const { Config } = await load('@deepseek-ai/dsh-llm-deepseek-api-key')
      const settings = Config(deepseek)
      routes.push({ provider: 'deepseek-official', ref: read(settings.apiKeyEnv), models: read(settings.models) })
    }
    const piAi = family('llm-pi-ai', '@deepseek-ai/dsh-llm-pi-ai')
    if (piAi !== undefined) {
      const { Config } = await load('@deepseek-ai/dsh-llm-pi-ai')
      for (const [route, profile] of Object.entries(read(Config(piAi).providers) ?? {})) {
        routes.push({ provider: route, ref: profile?.apiKeyEnv, models: profile?.models })
      }
    }
    if (allRoutes) {
      // Each route with the key reference it names and whether that key is set (never its value).
      const rows = []
      for (const route of routes) {
        const ref = typeof route.ref === 'string' && route.ref !== '' ? route.ref : null
        const configured = ref === null ? null : (await ctx.credentials.describe(credentialRef(ref))).configured === true
        rows.push({ provider: route.provider, ref, configured })
      }
      console.log(JSON.stringify({ status: 'routes', providers: rows }))
    }
    const providers = []
    for (const route of allRoutes ? [] : routes) {
      if (typeof route.ref !== 'string' || route.ref === '') continue
      const info = await ctx.credentials.describe(credentialRef(route.ref))
      if (info.configured !== true) continue
      const first = Array.isArray(route.models) ? route.models[0]?.id : undefined
      providers.push({ provider: route.provider, model: typeof first === 'string' ? first : '' })
    }
    if (!allRoutes) console.log(JSON.stringify({ status: 'keyed-providers', providers }))
  } else {
    // The route is the one the caller names. There is no profile default to fall back to:
    // a run with no chosen model is refused before it gets here (dm-258).
    if (!requestedProvider || !requestedModel) throw new DiagnosticUnavailable('no-model-chosen')
    provider = requestedProvider
    model = requestedModel
    let connection
    if (provider === 'deepseek-official') {
      const { Config } = await load('@deepseek-ai/dsh-llm-deepseek-api-key')
      connection = { apiKeyEnv: read(Config(config('llm-deepseek', '@deepseek-ai/dsh-llm-deepseek-api-key')).apiKeyEnv) }
    } else {
      const { Config } = await load('@deepseek-ai/dsh-llm-pi-ai')
      connection = read(Config(config('llm-pi-ai', '@deepseek-ai/dsh-llm-pi-ai')).providers)?.[provider]
      if (!connection) throw new DiagnosticUnavailable('provider-inspection-unavailable')
    }
    const ref = connection.apiKeyEnv
    const hasCredentialReference = ref !== undefined
    // Native provider authentication (ADC, grants, etc.) is not an API-key check.
    // Keep that limitation explicit instead of inventing a missing key or a pass.
    const info = hasCredentialReference ? await ctx.credentials.describe(credentialRef(ref)) : { configured: null }
    const ready = info.configured !== false
    console.log(JSON.stringify({
      ready, provider, model, authenticated: false,
      credential: { reference: ref ?? null, ...info },
      status: hasCredentialReference ? (ready ? 'configured' : 'missing-credential') : 'native-auth-unverified',
      // The same words as the README: the DSH home's .env, or Settings → Models. A key
      // exported in the shell reaches the run's own DSH but not its sandboxed steps.
      ...(ready ? {} : { error: `${provider} needs the key ${ref}, and none is saved. Add ${ref}=<your key> to ${join(home, '.env')} (or save it in Settings → Models), then run \`refactory doctor\` again. A key only exported in your shell reaches a run's own model calls but not create's sandboxed checks, which never see your shell's keys; the .env reaches both. Authentication has not been tested.` }),
    }))
    if (!ready) process.exitCode = 1
  }
} catch (error) {
  // A parser exception may quote a secret-bearing document. Emit only our stage.
  // An inspector's missing capability is not evidence of missing credentials.
  if (error instanceof DiagnosticUnavailable || stage === 'installed DSH modules') {
    console.log(JSON.stringify({ ready: null, status: 'diagnostic-unavailable',
      reason: error instanceof DiagnosticUnavailable ? error.reason : 'installed-inspector-unavailable',
      provider, model, authenticated: false,
      warning: 'Credential diagnostic unavailable for the selected runtime/configuration; credential readiness is unverified. Normal execution will perform its own checks.',
    }))
  } else {
    console.log(JSON.stringify({ ready: false, status: 'invalid-configuration',
      reason: stage, provider, model, authenticated: false,
      error: `Model readiness found invalid ${stage}. Check the selected headless profile, settings and managed credential store; no authenticated request was made.`,
    }))
    process.exitCode = 1
  }
} finally {
  for (const fiber of fibers.reverse()) await fiber.dispose()
}
