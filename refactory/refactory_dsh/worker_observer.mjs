/** Nonsecret route/usage receipts from DSH's public lifecycle/request seam. */
import { readFileSync, writeFileSync, renameSync, appendFileSync, realpathSync, closeSync, openSync, utimesSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { createRequire } from 'node:module'
export const name = 'refactory-worker-observer'
export const inject = ['agents', 'subagents']
/** The names DSH's out-of-process providers register under unless configured otherwise:
 * `@deepseek-ai/dsh-subagent-claude-code`'s and `-codex`'s defaults, and the ACP provider's
 * (DSH's `SubagentProvider.name` example). */
const OUT_OF_PROCESS_DEFAULTS = ['acp', 'claude-code', 'codex']
export function apply(ctx) {
  const path = process.env.REFACTORY_WORKER_RECEIPT
  if (!path) return
  const initial = JSON.parse(readFileSync(path, 'utf8'))
  // The session's sign of life (`model.activity_path`): touched on every streamed frame,
  // thinking included, and on every native worker message, at most once a second. The
  // model client's inactivity limit reads its time; a long thinking turn writes no
  // receipt until it ends, so the receipt alone would read as silence.
  const activity = path.replace(/\.json$/, '') + '.activity'
  let touched = 0
  function alive() {
    const now = Date.now()
    if (now - touched < 1000) return
    touched = now
    try {
      const at = new Date(now)
      try { utimesSync(activity, at, at) } catch { closeSync(openSync(activity, 'a')) }
    } catch {}
  }
  // A client retry runs a fresh worker process under the same receipt. The sessions
  // before this one keep their record (`earlier_sessions`) and their tokens count:
  // `usage` is the receipt's total across sessions, `session_usage` this session's own.
  const earlier = [...(initial.earlier_sessions ?? [])]
  // The last session's own usage: its session_usage, or nothing when it reported none.
  // Only a receipt no session of this observer has written yet holds it in `usage`.
  const lastUsage = 'session_usage' in initial ? initial.session_usage : (earlier.length ? null : initial.usage ?? null)
  if (ranBefore(initial, lastUsage)) {
    earlier.push({
      backend_session_id: initial.backend_session_id ?? null, runtime_session_id: initial.runtime_session_id ?? null,
      product_session_id: initial.product_session_id ?? null, stop_reason: initial.stop_reason ?? null,
      usage: lastUsage,
    })
  }
  const earlierTokens = earlier.reduce((sum, session) => sum + tokensOf(session.usage), 0)
  /** This session's usage with the earlier sessions' tokens added. */
  function combined(own) {
    if (earlier.length === 0 || own == null) return own
    return {
      ...own,
      tokens: Number.isSafeInteger(own.tokens) ? own.tokens + earlierTokens : own.tokens,
      ...(own.known_tokens != null ? { known_tokens: own.known_tokens + earlierTokens } : {}),
      earlier_sessions_tokens: earlierTokens, sessions: earlier.length + 1,
    }
  }
  function totals(own) {
    return { usage: combined(own), session_usage: own }
  }
  const sessions = new Map()
  let rootSessionId
  const streams = new Map()
  let incompleteNestedUsage = false
  const calls = []
  const nativeObservations = []
  let lastDelta = null
  function usage() {
    const known = calls.reduce((sum, call) => sum + call.tokens, 0)
    const inputTokens = calls.reduce((sum, call) => sum + (call.input_tokens ?? 0), 0)
    const outputTokens = calls.reduce((sum, call) => sum + (call.output_tokens ?? 0), 0)
    const cacheReadTokens = calls.reduce((sum, call) => sum + (call.cache_read_tokens ?? 0), 0)
    const cacheWriteTokens = calls.reduce((sum, call) => sum + (call.cache_write_tokens ?? 0), 0)
    const breakdown = { input_tokens: inputTokens, output_tokens: outputTokens,
      cache_read_tokens: cacheReadTokens, cache_write_tokens: cacheWriteTokens }
    return incompleteNestedUsage
      ? { status: 'unavailable', tokens: null, known_tokens: known, tokens_delta: lastDelta, calls: calls.length,
        ...breakdown, incomplete_nested_usage: true, reason: 'A delegated runtime has incomplete nested token coverage.' }
      : { status: 'measured', tokens: known, tokens_delta: lastDelta, calls: calls.length, ...breakdown }
  }
  function save(patch, state, summary) {
    const receipt = { ...JSON.parse(readFileSync(path, 'utf8')), ...patch }
    const temp = path + '.runtime.tmp'
    writeFileSync(temp, JSON.stringify(receipt, null, 2) + '\n')
    renameSync(temp, path)
    // Both places get the same bounded summary: what a reader needs is how many
    // requests were measured, not every one of them again.
    if (state) appendFileSync(join(dirname(dirname(path)), 'events.jsonl'), JSON.stringify({
      schema_version: 1, at: new Date().toISOString(), kind: 'worker',
      run_id: initial.run_id, node_id: initial.node_id, worker_id: initial.worker_id,
      state, summary, route: receipt.actual_route, usage: receipt.usage,
    }) + '\n')
  }
  const backend = initial.requested_route.worker_backend
  let dshVersion = null
  try { dshVersion = JSON.parse(readFileSync(join(process.env.REFACTORY_RUNTIME_ROOT, 'node_modules/@deepseek-ai/dsh/package.json'), 'utf8')).version } catch {}
  let productVersion = null
  if (backend !== 'dsh') {
    try {
      const adapter = join(process.env.REFACTORY_RUNTIME_ROOT, 'node_modules',
        backend === 'codex' ? '@deepseek-ai/dsh-subagent-codex' : '@deepseek-ai/dsh-subagent-claude-code', 'package.json')
      const resolve = createRequire(realpathSync(adapter))
      const manifest = backend === 'codex' ? resolve.resolve('@openai/codex/package.json')
        : join(dirname(resolve.resolve('@anthropic-ai/claude-agent-sdk')), 'package.json')
      productVersion = JSON.parse(readFileSync(manifest, 'utf8')).version
    } catch {}
  }
  const runtime = { backend: backend === 'dsh' ? 'dsh' : null, requested_backend: backend,
    adapter: '@deepseek-ai/dsh-subagent', adapter_version: dshVersion,
    version: backend === 'dsh' ? dshVersion : null, installed_product_version: productVersion,
    version_kind: backend === 'claude_code' ? 'agent-sdk' : 'runtime', source: 'installed-package' }
  // A new session starts with none of the last one's ids or usage, so a session that
  // ends before reporting is not counted again as the one before it.
  save({ runtime, ...(earlier.length ? { earlier_sessions: earlier, session_usage: null, backend_session_id: null,
    runtime_session_id: null, product_session_id: null, stop_reason: null } : {}) })
  ctx.on('refactory/worker-metadata', (parentId, metadata) => {
    if (backend !== 'dsh') {
      if (metadata.actual_route?.worker_backend === backend) {
        runtime.backend = backend
        runtime.version = productVersion
        runtime.source = 'started-pinned-provider'
      }
      save({ ...metadata, ...(metadata.usage ? totals(metadata.usage) : {}), runtime }, 'metadata',
        'Native worker route or usage observed')
      return
    }
    // A native descendant's model/usage is not the DSH coordinator's route or
    // complete usage total. Retain the observation with its delegating parent.
    incompleteNestedUsage = true
    nativeObservations.push({ parent_session_id: parentId, ...metadata })
    save({ native_observations: nativeObservations, ...totals(usage()) }, 'metadata', 'Delegated native usage is incomplete')
  })
  // A token or cost limit holds only for model calls made in this process. A provider with
  // `prepareContinuable` (dsh-base's spawn and fork) runs its children here, where this
  // observer meters them; one that only has `start` (ACP, Claude Code, Codex) runs them
  // elsewhere, unmetered. DSH lists no providers, so they are learned from the registry's
  // events, looked up by the names the installed out-of-process providers take by default
  // (a provider registered before this observer loaded sent its event unheard), and taken
  // from any child that started outside this process.
  const outside = new Set()
  const ranOutside = new Set()
  ctx.on('subagent/provider-added', provider => {
    if (provider.prepareContinuable === undefined) outside.add(provider.name)
    else outside.delete(provider.name)
  })
  ctx.on('subagent/provider-removed', name => outside.delete(name))
  function unmeteredProviders() {
    const found = new Set([...outside, ...ranOutside])
    for (const name of OUT_OF_PROCESS_DEFAULTS) {
      const provider = ctx.subagents.getProvider(name)
      if (provider && provider.prepareContinuable === undefined) found.add(name)
    }
    return [...found].sort()
  }
  ctx.on('agent/request', async ({ agent }, next) => {
    if (backend !== 'dsh') throw new Error(`External ${backend} worker cannot dispatch a DSH model request; check the worker-driver composition`)
    const ledger = process.env.REFACTORY_BUDGET_LEDGER
    const limits = ledger ? JSON.parse(readFileSync(ledger, 'utf8')).limits : undefined
    // An unmetered child's spend has neither a token count nor a price.
    const limited = limits?.max_tokens != null ? 'Token' : limits?.max_cost_usd != null ? 'Cost' : ''
    if (limited) {
      // There is no public pre-start interception hook for arbitrary providers;
      // refuse incompatible compositions before allowing a model/tool turn.
      const unsupported = unmeteredProviders()
      if (unsupported.length) throw new Error(`${limited}-limited DSH requires in-process subagent providers; unmetered providers: ${unsupported.join(', ')}`)
    }
    let route = await next()
    rootSessionId ??= agent.session.id
    // The effort is never set here: DSH fixes a step's provider, model and effort before
    // this hook runs and refuses a request that changes any of them. The route's effort
    // is selected before the agent starts (`agent-default-model` for a node's worker,
    // the graph runner's `--effort` for the coordinator), and what is recorded below is
    // the effort the request actually carries.
    // The route's output cap (a node route's `max_completion_tokens`, e.g. the
    // LiveMath solve node's) bounds every request of this worker, the root's
    // and any delegated child's alike: it is a limit on the node's calls, and a
    // child's own smaller cap is kept. DSH validates it as a positive integer.
    const cap = Number(initial.requested_route.max_completion_tokens || 0)
    if (backend === 'dsh' && Number.isSafeInteger(cap) && cap > 0) {
      route = { ...route, maxTokens: route.maxTokens != null && route.maxTokens < cap ? route.maxTokens : cap }
    }
    const actual = { worker_backend: 'dsh', provider: route.provider, model: route.model,
      effort: route.reasoningEffort ?? null,
      ...(route.maxTokens != null ? { max_tokens: route.maxTokens } : {}), source: 'runtime-request' }
    sessions.set(agent.session.id, actual)
    save({ ...(agent.session.id === rootSessionId ? { actual_route: actual, runtime_session_id: rootSessionId } : {}),
      sessions: Object.fromEntries(sessions) }, 'running',
      `DSH request: ${route.provider}/${route.model}`)
    return route
  })
  ctx.on('refactory/worker-activity', () => alive())
  ctx.on('agent/assistant-stream', ({ agent, frame }) => {
    alive()
    const key = `${agent.session.id}:${frame.attemptId ?? 'current'}`
    if (frame.type === 'start') streams.set(agent.session.id, { id: key, usage: undefined })
    if (frame.type === 'chunk' && frame.chunk.type === 'usage') {
      const current = streams.get(agent.session.id) ?? { id: key }
      current.usage = frame.chunk.usage
      streams.set(agent.session.id, current)
    }
    if (frame.type !== 'end') return
    const current = streams.get(agent.session.id)
    if (!current?.usage) {
      incompleteNestedUsage = true
      save(totals(usage()), 'usage', 'A completed request did not report token usage')
      streams.delete(agent.session.id)
      return
    }
    const measured = current.usage
    const total = measured.totalTokens ?? (measured.inputTokens + measured.outputTokens + (measured.cacheReadTokens ?? 0) + (measured.cacheWriteTokens ?? 0))
    if (!Number.isSafeInteger(total) || total < 0) {
      incompleteNestedUsage = true
      save(totals(usage()), 'usage', 'A completed request reported incomplete token usage')
      streams.delete(agent.session.id)
      return
    }
    lastDelta = total
    calls.push({ session_id: agent.session.id, tokens: total,
      input_tokens: measured.inputTokens ?? 0, output_tokens: measured.outputTokens ?? 0,
      cache_read_tokens: measured.cacheReadTokens ?? 0, cache_write_tokens: measured.cacheWriteTokens ?? 0 })
    save(totals(usage()),
      'usage', `Measured ${total} tokens`)
    lastDelta = null
    streams.delete(agent.session.id)
  })
  ctx.on('subagent/start', info => {
    if (backend === 'dsh' && !info.local) {
      incompleteNestedUsage = true
      ranOutside.add(info.provider)
    }
    save({ backend_session_id: info.id, ...(incompleteNestedUsage ? totals(usage()) : {}) },
      'running', `Worker accepted by ${info.provider}`)
  })
  ctx.on('subagent/end', info => save({ stop_reason: info.stopReason }, info.stopReason, `Worker ${info.stopReason}`))
}

/** Whether a receipt shows a session already ran under it (a client retry follows). */
function ranBefore(receipt, usage) {
  return Boolean(receipt.backend_session_id || receipt.runtime_session_id || receipt.product_session_id)
    || tokensOf(usage) > 0
}

/** The tokens a usage record counts: its total, else what is known of it, else none. */
function tokensOf(usage) {
  if (Number.isSafeInteger(usage?.tokens)) return usage.tokens
  return Number.isSafeInteger(usage?.known_tokens) ? usage.known_tokens : 0
}
