import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import assert from 'node:assert/strict'
import { apply } from '../refactory_dsh/worker_observer.mjs'

const root = mkdtempSync(join(tmpdir(), 'refactory-observer-'))
try {
  const directory = join(root, '.refactory', 'workers')
  mkdirSync(directory, { recursive: true })
  const path = join(directory, 'one.json')
  writeFileSync(path, JSON.stringify({ requested_route: { worker_backend: 'dsh' }, worker_id: 'one', run_id: root,
    usage: { status: 'unavailable', tokens: null } }))
  process.env.REFACTORY_WORKER_RECEIPT = path
  const events = new Map()
  apply({ on: (name, callback) => events.set(name, callback), subagents: { getProvider: () => undefined } })
  const agent = { session: { id: 'dsh-parent' } }
  const request = events.get('agent/request')
  const stream = events.get('agent/assistant-stream')
  await request({ agent }, async () => ({ provider: 'dsh-p', model: 'dsh-model' }))
  stream({ agent, frame: { type: 'start' } })
  stream({ agent, frame: { type: 'chunk', chunk: { type: 'usage', usage: { inputTokens: 5, outputTokens: 4, cacheReadTokens: 2, totalTokens: 11 } } } })
  stream({ agent, frame: { type: 'end' } })
  events.get('refactory/worker-metadata')('dsh-parent', { actual_route: { model: 'external-model' }, usage: { tokens: 90, status: 'measured' } })
  events.get('subagent/start')({ id: 'external', provider: 'codex', local: false })
  stream({ agent, frame: { type: 'start' } })
  stream({ agent, frame: { type: 'chunk', chunk: { type: 'usage', usage: { inputTokens: 8, outputTokens: 3, cacheWriteTokens: 2, totalTokens: 13 } } } })
  stream({ agent, frame: { type: 'end' } })
  const receipt = JSON.parse(readFileSync(path))
  assert.equal(receipt.actual_route.model, 'dsh-model')
  assert.equal(receipt.usage.status, 'unavailable')
  assert.equal(receipt.usage.tokens, null)
  assert.equal(receipt.usage.known_tokens, 24)
  assert.equal(receipt.usage.input_tokens, 13)
  assert.equal(receipt.usage.output_tokens, 7)
  assert.equal(receipt.usage.cache_read_tokens, 2)
  assert.equal(receipt.usage.cache_write_tokens, 2)
  assert.equal(receipt.native_observations[0].actual_route.model, 'external-model')

  const ledger = join(root, 'budget.json')
  writeFileSync(ledger, JSON.stringify({ limits: { max_tokens: 1000 } }))
  process.env.REFACTORY_BUDGET_LEDGER = ledger
  // That session's codex child ran outside the meter: under a limit, its next turn stops.
  let called = false
  await assert.rejects(request({ agent }, async () => { called = true }), /unmetered providers: codex$/)
  assert.equal(called, false)
  // A cost limit refuses it the same way: an unmetered child's spend has no price.
  writeFileSync(ledger, JSON.stringify({ limits: { max_cost_usd: 5 } }))
  await assert.rejects(request({ agent }, async () => { called = true }),
    /Cost-limited DSH requires in-process subagent providers; unmetered providers: codex$/)
  assert.equal(called, false)
  writeFileSync(ledger, JSON.stringify({ limits: { max_tokens: 1000 } }))
  // A fresh session reads DSH's registry (it lists nothing): a provider with
  // `prepareContinuable` runs its children here and is metered; one that only starts them
  // elsewhere is not, whether it registers after the observer (its event says so) or
  // before it under a default name (looked up).
  const registry = new Map([['spawn', { name: 'spawn', prepareContinuable() {} }],
    ['codex', { name: 'codex', prepareContinuable() {} }]])
  apply({ on: (name, callback) => events.set(name, callback), subagents: { getProvider: name => registry.get(name) } })
  const limited = events.get('agent/request')
  await limited({ agent }, async () => ({ provider: 'dsh-p', model: 'dsh-model' }))
  events.get('subagent/provider-added')({ name: 'remote', start() {} })
  events.get('subagent/provider-added')({ name: 'fork', prepareContinuable() {} })
  called = false
  await assert.rejects(limited({ agent }, async () => { called = true }), /unmetered providers: remote$/)
  assert.equal(called, false)
  events.get('subagent/provider-removed')('remote')
  await limited({ agent }, async () => ({ provider: 'dsh-p', model: 'dsh-model' }))
  registry.set('claude-code', { name: 'claude-code', start() {} })
  await assert.rejects(limited({ agent }, async () => { called = true }), /unmetered providers: claude-code$/)
  assert.equal(called, false)
  registry.delete('claude-code')
  // A miscomposed external worker must fail before entering DSH transport.
  writeFileSync(path, JSON.stringify({ requested_route: { worker_backend: 'codex' }, worker_id: 'external', run_id: root,
    usage: { status: 'unavailable', tokens: null } }))
  apply({ on: (name, callback) => events.set(name, callback), subagents: { getProvider: () => undefined } })
  let fallback = false
  await assert.rejects(events.get('agent/request')({ agent }, async () => { fallback = true }), /cannot dispatch a DSH model request/)
  assert.equal(fallback, false)
  assert.equal(JSON.parse(readFileSync(path)).runtime.backend, null)
  assert.equal(JSON.parse(readFileSync(path)).runtime.version, null)
  console.log('worker observer accounting and capability boundaries passed')

  // --- A2: tokens_delta on usage events ---
  {
    const deltaRoot = mkdtempSync(join(tmpdir(), 'refactory-delta-'))
    try {
      const deltaDir = join(deltaRoot, '.refactory', 'workers')
      mkdirSync(deltaDir, { recursive: true })
      const deltaPath = join(deltaDir, 'delta.json')
      writeFileSync(deltaPath, JSON.stringify({
        requested_route: { worker_backend: 'dsh' },
        worker_id: 'delta', run_id: deltaRoot, node_id: 'test_node',
        usage: { status: 'unavailable', tokens: null }
      }))
      const savedReceipt = process.env.REFACTORY_WORKER_RECEIPT
      process.env.REFACTORY_WORKER_RECEIPT = deltaPath
      const deltaEvents = new Map()
      apply({
        on: (name, callback) => deltaEvents.set(name, callback),
        subagents: { getProvider: () => undefined }
      })
      const deltaAgent = { session: { id: 'delta-session' } }
      const deltaRequest = deltaEvents.get('agent/request')
      const deltaStream = deltaEvents.get('agent/assistant-stream')

      // First completion: 11 tokens
      await deltaRequest({ agent: deltaAgent }, async () => ({ provider: 'p', model: 'm' }))
      deltaStream({ agent: deltaAgent, frame: { type: 'start' } })
      deltaStream({ agent: deltaAgent, frame: { type: 'chunk', chunk: { type: 'usage', usage: { totalTokens: 11 } } } })
      deltaStream({ agent: deltaAgent, frame: { type: 'end' } })

      // Second completion: 13 tokens
      await deltaRequest({ agent: deltaAgent }, async () => ({ provider: 'p', model: 'm' }))
      deltaStream({ agent: deltaAgent, frame: { type: 'start' } })
      deltaStream({ agent: deltaAgent, frame: { type: 'chunk', chunk: { type: 'usage', usage: { totalTokens: 13 } } } })
      deltaStream({ agent: deltaAgent, frame: { type: 'end' } })

      // Parse events.jsonl for usage events
      const eventsContent = readFileSync(join(deltaRoot, '.refactory', 'events.jsonl'), 'utf8')
      const usageEvents = eventsContent.trim().split('\n')
        .map(line => JSON.parse(line))
        .filter(e => e.kind === 'worker' && e.state === 'usage')

      assert.equal(usageEvents.length, 2, 'should have 2 usage events')
      // First event: tokens_delta=11, tokens=11
      assert.equal(usageEvents[0].usage.tokens_delta, 11)
      assert.equal(usageEvents[0].usage.tokens, 11)
      // Second event: tokens_delta=13, tokens=24
      assert.equal(usageEvents[1].usage.tokens_delta, 13)
      assert.equal(usageEvents[1].usage.tokens, 24)
      // Sum of deltas equals final tokens
      const deltaSum = usageEvents.reduce((sum, e) => sum + e.usage.tokens_delta, 0)
      assert.equal(deltaSum, usageEvents[usageEvents.length - 1].usage.tokens)

      process.env.REFACTORY_WORKER_RECEIPT = savedReceipt
      console.log('tokens_delta accounting passed')
    } finally {
      rmSync(deltaRoot, { recursive: true, force: true })
    }
  }

  // --- ASK-3: effort isolation ---
  {
    const effortRoot = mkdtempSync(join(tmpdir(), 'refactory-effort-'))
    try {
      const effortDir = join(effortRoot, '.refactory', 'workers')
      mkdirSync(effortDir, { recursive: true })
      const effortPath = join(effortDir, 'effort.json')
      writeFileSync(effortPath, JSON.stringify({
        requested_route: { worker_backend: 'dsh', effort: 'high' },
        worker_id: 'effort', run_id: effortRoot, node_id: 'test_node',
        usage: { status: 'unavailable', tokens: null }
      }))
      const savedReceipt = process.env.REFACTORY_WORKER_RECEIPT
      process.env.REFACTORY_WORKER_RECEIPT = effortPath
      const effortEvents = new Map()
      apply({
        on: (name, callback) => effortEvents.set(name, callback),
        subagents: { getProvider: () => undefined }
      })
      const effortRequest = effortEvents.get('agent/request')

      // DSH 0.2.2 fixes each step's effort before `agent/request` and refuses a request
      // that changes it, so the hook passes the selected route through unchanged --
      // the root's included, whatever effort the receipt requested -- and records it.
      const rootAgent = { session: { id: 'root-session' } }
      const rootRoute = await effortRequest({ agent: rootAgent }, async () => ({ provider: 'p', model: 'm', reasoningEffort: 'high' }))
      assert.equal(rootRoute.reasoningEffort, 'high', 'the root keeps its selected effort')
      let recorded = JSON.parse(readFileSync(effortPath, 'utf8'))
      assert.equal(recorded.actual_route.effort, 'high', 'the root\'s effort is recorded as the request carried it')

      // A root whose selection carries no effort is not given one on the request.
      const unselectedPath = join(effortDir, 'unselected.json')
      writeFileSync(unselectedPath, JSON.stringify({
        requested_route: { worker_backend: 'dsh', effort: 'high' },
        worker_id: 'unselected', run_id: effortRoot, node_id: 'test_node',
        usage: { status: 'unavailable', tokens: null }
      }))
      process.env.REFACTORY_WORKER_RECEIPT = unselectedPath
      const unselectedEvents = new Map()
      apply({ on: (name, callback) => unselectedEvents.set(name, callback), subagents: { getProvider: () => undefined } })
      const unselected = await unselectedEvents.get('agent/request')({ agent: { session: { id: 'bare-root' } } },
        async () => ({ provider: 'p', model: 'm' }))
      assert.equal(unselected.reasoningEffort, undefined, 'a request is never given an effort its selection lacks')
      recorded = JSON.parse(readFileSync(unselectedPath, 'utf8'))
      assert.equal(recorded.actual_route.effort, null, 'the recorded effort is the one the request carried')
      process.env.REFACTORY_WORKER_RECEIPT = effortPath

      // Child session with its own effort keeps it.
      const childWithEffort = { session: { id: 'child-with-effort' } }
      const childRoute = await effortRequest({ agent: childWithEffort }, async () => ({ provider: 'p', model: 'm', reasoningEffort: 'low' }))
      assert.equal(childRoute.reasoningEffort, 'low', 'child with own effort should keep it')
      recorded = JSON.parse(readFileSync(effortPath, 'utf8'))
      assert.equal(recorded.sessions['child-with-effort'].effort, 'low', 'a child\'s effort is recorded per session')

      // Child session without effort gets none (not the root's).
      const childWithoutEffort = { session: { id: 'child-without-effort' } }
      const noEffortRoute = await effortRequest({ agent: childWithoutEffort }, async () => ({ provider: 'p', model: 'm' }))
      assert.equal(noEffortRoute.reasoningEffort, undefined, 'child without effort should get none')

      process.env.REFACTORY_WORKER_RECEIPT = savedReceipt
      console.log('effort isolation passed')
    } finally {
      rmSync(effortRoot, { recursive: true, force: true })
    }
  }

  // --- G31: the route's output cap reaches the DSH request ---
  {
    const capRoot = mkdtempSync(join(tmpdir(), 'refactory-cap-'))
    try {
      const capDir = join(capRoot, '.refactory', 'workers')
      mkdirSync(capDir, { recursive: true })
      const savedReceipt = process.env.REFACTORY_WORKER_RECEIPT
      const hook = (route, id) => {
        const capPath = join(capDir, id + '.json')
        writeFileSync(capPath, JSON.stringify({
          requested_route: route, worker_id: id, run_id: capRoot, node_id: 'solve',
          usage: { status: 'unavailable', tokens: null }
        }))
        process.env.REFACTORY_WORKER_RECEIPT = capPath
        const capEvents = new Map()
        apply({ on: (name, callback) => capEvents.set(name, callback), subagents: { getProvider: () => undefined } })
        return { request: capEvents.get('agent/request'), path: capPath }
      }

      // A capped route: the root request and a child's both carry it as a number.
      const capped = hook({ worker_backend: 'dsh', max_completion_tokens: '16384' }, 'capped')
      const root = await capped.request({ agent: { session: { id: 'cap-root' } } }, async () => ({ provider: 'p', model: 'm' }))
      assert.equal(root.maxTokens, 16384, 'root request should carry the route cap')
      assert.equal(JSON.parse(readFileSync(capped.path)).actual_route.max_tokens, 16384)
      const child = await capped.request({ agent: { session: { id: 'cap-child' } } }, async () => ({ provider: 'p', model: 'm' }))
      assert.equal(child.maxTokens, 16384, 'a child request is bounded by the same cap')
      const smaller = await capped.request({ agent: { session: { id: 'cap-small' } } }, async () => ({ provider: 'p', model: 'm', maxTokens: 100 }))
      assert.equal(smaller.maxTokens, 100, 'a smaller cap already on the request is kept')

      // No cap on the route: the request carries none and the receipt records none.
      const open = hook({ worker_backend: 'dsh' }, 'open')
      const free = await open.request({ agent: { session: { id: 'open-root' } } }, async () => ({ provider: 'p', model: 'm' }))
      assert.equal('maxTokens' in free, false, 'an uncapped route must not add maxTokens')
      assert.equal('max_tokens' in JSON.parse(readFileSync(open.path)).actual_route, false)

      process.env.REFACTORY_WORKER_RECEIPT = savedReceipt
      console.log('route output cap passed')
    } finally {
      rmSync(capRoot, { recursive: true, force: true })
    }
  }

  // --- T-9: journal usage is bounded; a 30-request worker stays linear ---
  {
    const linearRoot = mkdtempSync(join(tmpdir(), 'refactory-linear-'))
    try {
      const linearDir = join(linearRoot, '.refactory', 'workers')
      mkdirSync(linearDir, { recursive: true })
      const linearPath = join(linearDir, 'linear.json')
      writeFileSync(linearPath, JSON.stringify({
        requested_route: { worker_backend: 'dsh' },
        worker_id: 'linear', run_id: linearRoot, node_id: 'test_node',
        usage: { status: 'unavailable', tokens: null }
      }))
      const savedReceipt = process.env.REFACTORY_WORKER_RECEIPT
      process.env.REFACTORY_WORKER_RECEIPT = linearPath
      const linearEvents = new Map()
      apply({
        on: (name, callback) => linearEvents.set(name, callback),
        subagents: { getProvider: () => undefined }
      })
      const agent = { session: { id: 'linear-session' } }
      const request = linearEvents.get('agent/request')
      const stream = linearEvents.get('agent/assistant-stream')
      for (let i = 1; i <= 30; i++) {
        await request({ agent }, async () => ({ provider: 'p', model: 'm' }))
        stream({ agent, frame: { type: 'start' } })
        stream({ agent, frame: { type: 'chunk', chunk: { type: 'usage', usage: { totalTokens: i } } } })
        stream({ agent, frame: { type: 'end' } })
      }

      const records = readFileSync(join(linearRoot, '.refactory', 'events.jsonl'), 'utf8')
        .trim().split('\n').map(line => JSON.parse(line))
      const usageRecords = records.filter(record => record.kind === 'worker' && record.state === 'usage')
      assert.equal(usageRecords.length, 30)
      // No record carries the cumulative call log any more (R-3.1).
      for (const record of records) {
        assert.ok(!Array.isArray(record.usage?.calls),
          `record ${record.state} carries usage.calls as an array`)
      }
      // The count and the token totals survive (SD-7).
      assert.equal(usageRecords[29].usage.calls, 30)
      assert.equal(usageRecords[29].usage.tokens, 465)
      assert.equal(usageRecords[9].usage.calls, 10)
      // Linear, not quadratic: a usage summary grows by a digit when its count
      // and token total gain one, where the array grew by a whole
      // {session_id, tokens} entry for every request behind it.
      const widths = usageRecords.map(record => JSON.stringify(record.usage).length)
      for (const width of widths) {
        assert.ok(width <= 160, `usage width ${width} grows with the requests behind it: ${widths}`)
      }

      process.env.REFACTORY_WORKER_RECEIPT = savedReceipt
      console.log('bounded journal usage passed')
    } finally {
      rmSync(linearRoot, { recursive: true, force: true })
    }
  }
} finally {
  rmSync(root, { recursive: true, force: true })
}
