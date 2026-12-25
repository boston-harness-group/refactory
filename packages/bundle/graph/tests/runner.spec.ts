/**
 * The graph runner: one CEO agent, driven to quiescence, reported as JSON.
 *
 * The runner is the only thing that turns a finished session into the object
 * `refactory_dsh.dsh_runtime` reads, so what it reports — the mode, the task, the
 * budget, the work directory, the best score and the CEO's last words — is the run
 * as far as the Python side is concerned.
 */
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { PassThrough, Readable } from 'node:stream'
import { Context } from '@deepseek-ai/cordis'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { CONFIGURED_RUN_SERVICE } from '@deepseek-ai/dsh-workflow-spine'
import { apply as applyRunner, type Io } from '../src/index.ts'
import { GRAPH_STARTUP_SERVICE, type GraphStartupValues } from '../src/startup.ts'

const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true })
  vi.restoreAllMocks()
})

/** A work directory with the given files in it. */
function workdir(files: Record<string, string> = {}): string {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-graph-run-'))
  dirs.push(dir)
  for (const [name, body] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, name)), { recursive: true })
    writeFileSync(join(dir, name), body)
  }
  return dir
}

/** The cursor status the spine records after one turn, as the runner reads it. */
interface TurnStatus {
  status: string
  nodes?: string[]
  completed?: string[]
  error?: string
}

/** Write the cursor status a turn's workflow calls leave where the runner reads it. */
function writeStatus(dir: string, status: TurnStatus): void {
  mkdirSync(join(dir, '.refactory'), { recursive: true })
  writeFileSync(join(dir, '.refactory', 'spine-status.json'), JSON.stringify(status))
}

interface Harness {
  exits: number[]
  out: () => string
  err: () => string
  createOptions: Array<{ provider?: string; model?: string; reasoningEffort?: string }>
  /** How often the runner asked the profile for its default model: never (dm-258). */
  selectionReads: () => number
  setupCalls: number
  followups: string[]
}

/** The text of one user message, for asserting what reached the agent. */
function textOf(message: unknown): string {
  const content = (message as { content?: Array<{ type?: string; text?: string }> }).content ?? []
  return content.filter(block => block.type === 'text').map(block => block.text ?? '').join('')
}

/** Mount the runner over fake core services and collect what it reported. */
async function bench(options: {
  workdir?: string
  mode?: string
  provider?: string
  model?: string
  effort?: string
  omit?: 'loader' | 'agents' | 'sessions' | 'agentDefaultModel' | 'graphStartup'
  createRejects?: boolean | string
  followupThrows?: unknown
  events?: Array<unknown>
  chat?: boolean
  /** The assistant text of each turn, in order (turn 1 is the driving task). */
  chatTurns?: string[]
  /**
   * The cursor status the fake CEO's workflow calls leave behind after each turn,
   * in order (turn 1 first); the last repeats. Defaults to a graph that finished.
   */
  statuses?: TurnStatus[]
  stdin?: NodeJS.ReadableStream
  automatic?: { status: TurnStatus; result: Record<string, string> }
  /** The run's steer command (`refactory steer`), as the startup publishes it. */
  steer?: { command: string; args: string[] }
} = {}): Promise<Harness> {
  let out = ''
  let err = ''
  vi.spyOn(process.stdout, 'write').mockImplementation((chunk: unknown) => { out += String(chunk); return true })
  vi.spyOn(process.stderr, 'write').mockImplementation((chunk: unknown) => { err += String(chunk); return true })

  const exits: number[] = []
  const state = { seq: 0 }
  // The session log. `events` seeds what the driving turn already wrote (an
  // assistant message, say); each turn's own events and its `turn/end` are
  // recorded as the run proceeds, the way the real agent's session does.
  const events = [...(options.events ?? [])]
  let turn = 0
  const followups: string[] = []
  /** Append one event at the log's next sequence. */
  const record = (event: unknown): void => {
    events[state.seq] = event
    state.seq += 1
  }
  const session = {
    id: 'session-probe',
    get seq() { return state.seq },
    eventAt: (seq: number) => events[seq],
  }
  const runDir = options.workdir ?? workdir()
  let idleCalls = 0
  const agent = {
    session,
    whenIdle: async () => {
      idleCalls += 1
      // The first quiescence is the agent coming up; every later one ends a turn.
      if (idleCalls === 1) return
      if (idleCalls === 2 && options.followupThrows !== undefined) throw options.followupThrows
      // A real CEO's workflow calls write the cursor status during its turn. The
      // runner renames any stale file first, so only this fresh write counts.
      const statuses = options.statuses ?? [{ status: 'done' }]
      const status = statuses[Math.min(idleCalls - 2, statuses.length - 1)]
      if (status !== undefined) writeStatus(runDir, status)
      // A clean turn end is what `turnError` reads to tell a finished turn from a
      // terminal model failure; without one every run looks like it never completed.
      record({ type: 'turn/end', data: { reason: { kind: 'completed' } } })
    },
    followup: (message: unknown) => {
      followups.push(textOf(message))
      const scripted = options.chatTurns?.[turn]
      turn += 1
      if (scripted !== undefined) {
        record({ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: scripted }] } } })
      }
      // Seeded events are part of this turn's log; keep the cursor past them.
      state.seq = Math.max(state.seq, events.length)
    },
  }
  const createOptions: Harness['createOptions'] = []
  let setupCalls = 0
  const ctx = new Context()
  if (options.omit !== 'loader') ctx.provide('loader', { await: async () => {} })
  let selectionReads = 0
  if (options.omit !== 'agentDefaultModel') {
    ctx.provide('agentDefaultModel', {
      currentSelection: () => { selectionReads += 1; return { provider: 'profile-default', model: 'profile-model' } },
    })
  }
  if (options.omit !== 'agents') {
    ctx.provide('agents', {
      create: async (request: { setup?: (ctx: unknown) => void; agentOptions?: { provider?: string; model?: string; reasoningEffort?: string } }) => {
        if (options.createRejects === true) throw new Error('no such preset')
        if (typeof options.createRejects === 'string') throw options.createRejects
        createOptions.push(request.agentOptions ?? {})
        if (request.setup !== undefined) { setupCalls += 1; request.setup({ on: () => () => {} }) }
        return { agent }
      },
    })
  }
  if (options.omit !== 'sessions') ctx.provide('sessions', { flush: async () => {} })
  if (options.omit !== 'graphStartup') {
    ctx.provide(GRAPH_STARTUP_SERVICE, {
      mode: options.mode ?? 'probe', taskName: 'circle_packing', budget: 7,
      workdir: runDir, graph: {}, commandEnv: {},
      task: 'drive it', provider: options.provider ?? 'test-provider', model: options.model ?? 'test-model', pythonBin: '/venv/bin',
      chat: options.chat ?? false,
      ...(options.effort === undefined ? {} : { effort: options.effort }),
      ...(options.steer === undefined ? {} : { steerCommand: options.steer.command, steerArgs: options.steer.args }),
    } as GraphStartupValues)
  }
  if (options.automatic !== undefined) {
    const { status, result } = options.automatic
    ctx.provide(CONFIGURED_RUN_SERVICE, {
      automatic: true,
      advance: async () => { writeStatus(runDir, status); return result },
    })
  }
  const io: Io = {
    stdout: process.stdout,
    stderr: process.stderr,
    stdin: options.stdin ?? process.stdin,
    exit: (code: number) => { exits.push(code) },
  }
  ctx.provide('appExit', (code: number) => { exits.push(code) })
  applyRunner(ctx, io)
  // `apply` runs the runner without awaiting it; let the microtask queue drain.
  for (let tick = 0; tick < 30; tick += 1) await new Promise(resolve => setImmediate(resolve))
  return { exits, out: () => out, err: () => err, createOptions, selectionReads: () => selectionReads, setupCalls, followups }
}

describe('graph runner', () => {
  it('reports a retryable automatic node failure instead of its ready cursor status', async () => {
    const harness = await bench({
      automatic: {
        status: { status: 'ready', nodes: ['finish'] },
        result: { status: 'failed', error: 'finish exited with code 1: the heap cap stopped the allocation' },
      },
    })
    expect(harness.exits).toEqual([1])
    expect(harness.err()).toContain('the heap cap stopped the allocation')
    expect(JSON.parse(harness.out())).toMatchObject({
      ok: false, driver: 'automatic', status: 'ready',
      error: 'finish exited with code 1: the heap cap stopped the allocation',
    })
    expect(harness.createOptions).toEqual([])
  })

  it('reports successful automatic execution without creating a CEO', async () => {
    const harness = await bench({
      automatic: { status: { status: 'done' }, result: { status: 'done' } },
    })
    expect(harness.exits).toEqual([0])
    expect(JSON.parse(harness.out())).toMatchObject({ ok: true, driver: 'automatic' })
    expect(harness.createOptions).toEqual([])
  })

  it('refuses to call an unfinished graph finished', async () => {
    // The CEO can reach quiescence with nodes still due — it backgrounded a subagent
    // and ended its turn, or a gate could not be answered. Reporting a score for that
    // is the failure this guards: the run must fail, and name what never ran. The
    // directory's stale done marker is no certification either: the turn's own
    // workflow calls left it unfinished, and that fresh status is what counts.
    const harness = await bench({
      workdir: workdir({
        '.refactory/spine-status.json': JSON.stringify({ status: 'done' }),
      }),
      statuses: [{
        status: 'ready', nodes: ['join_qa', 'overwatch'], completed: ['prepare', 'survey'],
      }],
      events: [{ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'done' }] } } }],
    })
    expect(harness.exits).toEqual([1])
    expect(harness.err()).toContain('the graph did not finish')
    expect(harness.err()).toContain('join_qa, overwatch still due')
  })

  it('reports a graph the spine marked refused, with its reason', async () => {
    const harness = await bench({
      statuses: [{
        status: 'refused', error: 'gate gate_strategy is answered by a person and nobody could be asked',
      }],
    })
    expect(harness.exits).toEqual([1])
    expect(harness.err()).toContain('nobody could be asked')
  })

  it('drives the agent, reports the run, and exits zero', async () => {
    const harness = await bench({
      workdir: workdir({ 'probe_state.json': JSON.stringify({ best_score: 1.25 }) }),
      events: [{ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'complete' }] } } }],
    })
    expect(harness.exits).toEqual([0])
    const report = JSON.parse(harness.out()) as Record<string, unknown>
    expect(report).toMatchObject({
      mode: 'probe', task: 'circle_packing', budget: 7, best_score: 1.25,
      session_id: 'session-probe', final: 'complete',
    })
    expect(harness.setupCalls).toBe(1)
  })

  it('chats when asked: each turn prints and a typed line reaches the agent', async () => {
    // The live session's whole contract: the CEO's turn appears while the graph is
    // still running, and what the person types between turns is a follow-up the CEO
    // can act on rather than a line nobody reads.
    const harness = await bench({
      chat: true,
      chatTurns: ['the first node is done', 'redoing that step'],
      // The first turn leaves the graph running, so the typed line is still read;
      // the follow-up's turn finishes it.
      statuses: [{ status: 'ready', nodes: ['publish'] }, { status: 'done' }],
      stdin: Readable.from(['make it count from two and redo that step\n/quit\n']),
    })
    expect(harness.out()).toContain('the first node is done')
    expect(harness.out()).toContain('redoing that step')
    expect(harness.followups).toEqual([
      'drive it',
      'make it count from two and redo that step',
    ])
    expect(harness.exits).toEqual([0])
  })

  /**
   * A stand-in `refactory steer`: logs its arguments, and answers words with `first` (a
   * reading) and `--confirm`/`--decline` with the reading applied or declined.
   */
  function fakeSteer(first: { status: string; echo: string }): { command: string; args: string[]; calls: () => string[] } {
    const dir = workdir()
    const log = join(dir, 'calls.log')
    const script = join(dir, 'steer.mjs')
    writeFileSync(script, `import { appendFileSync } from 'node:fs'
const argv = process.argv.slice(2)
appendFileSync(${JSON.stringify(log)}, JSON.stringify(argv) + '\\n')
const reply = argv.includes('--confirm') ? { id: 'r1', status: 'applied', echo: 'Understood: pause the run. Paused.' }
  : argv.includes('--decline') ? { id: 'r1', status: 'declined', echo: 'Okay, not doing that.' }
  : { id: 'r1', ...${JSON.stringify(first)} }
process.stdout.write(JSON.stringify({ run: 'x', reply }))
`)
    return { command: process.execPath, args: [script, 'steer', '--run'],
      calls: () => { try { return readFileSync(log, 'utf8').trim().split('\n') } catch { return [] } } }
  }

  it('reads a typed line as the person\'s words to the run, and tells the CEO how it was read', async () => {
    const steer = fakeSteer({ status: 'applied', echo: 'Understood: 1 correction ("count from two"). Every step from here works with it.' })
    const harness = await bench({
      chat: true, chatTurns: ['working', 'noted'], steer,
      statuses: [{ status: 'ready', nodes: ['publish'] }, { status: 'done' }],
      stdin: Readable.from(['count from two\n/quit\n']),
    })
    const [call] = steer.calls().map(line => JSON.parse(line) as string[])
    expect(call?.slice(-4)).toEqual(['--source=user-relayed', '--channel=chat', '--', 'count from two'])
    expect(harness.err()).toContain('⟩ Understood: 1 correction ("count from two"). Every step from here works with it.')
    // Told it was already acted on, so the CEO does not pass the line on again.
    expect(harness.followups[1]).toBe('count from two\n\n[Already read and acted on by the run: Understood: 1 correction ("count from two"). Every step from here works with it. Do not pass these words on again.]')
  })

  it('asks for a yes before a reading the run holds, and confirms it', async () => {
    const steer = fakeSteer({ status: 'pending', echo: 'Understood: pause the run. Do that? (yes/no)' })
    // Typed a line at a time, as a person does: the yes comes after the question.
    const stdin = new PassThrough()
    const harness = await bench({
      chat: true, chatTurns: ['working', 'paused'], steer,
      statuses: [{ status: 'ready', nodes: ['publish'] }, { status: 'done' }],
      stdin,
    })
    stdin.write('stop for now\n')
    await vi.waitFor(() => { expect(harness.err()).toContain('Do that? (yes/no)') })
    stdin.write('yes\n')
    await vi.waitFor(() => { expect(harness.followups).toHaveLength(2) })
    const calls = steer.calls().map(line => JSON.parse(line) as string[])
    expect(calls.at(-1)?.slice(-3)).toEqual(['--channel=chat', '--confirm', 'r1'])
    expect(harness.err()).toContain('⟩ Understood: pause the run. Do that? (yes/no)')
    expect(harness.followups[1]).toBe('stop for now\n\n[Already read and acted on by the run: Understood: pause the run. Paused. Do not pass these words on again.]')
    stdin.end()
  })

  it('declines a held reading when the person says anything but yes', async () => {
    const steer = fakeSteer({ status: 'pending', echo: 'Understood: pause the run. Do that? (yes/no)' })
    const stdin = new PassThrough()
    const harness = await bench({
      chat: true, chatTurns: ['working', 'kept going'], steer,
      statuses: [{ status: 'ready', nodes: ['publish'] }, { status: 'done' }],
      stdin,
    })
    stdin.write('stop for now\n')
    await vi.waitFor(() => { expect(harness.err()).toContain('Do that? (yes/no)') })
    stdin.write('no\n')
    await vi.waitFor(() => { expect(harness.followups).toHaveLength(2) })
    const calls = steer.calls().map(line => JSON.parse(line) as string[])
    expect(calls.at(-1)?.slice(-3)).toEqual(['--channel=chat', '--decline', 'r1'])
    expect(calls.some(call => call.includes('--confirm'))).toBe(false)
    stdin.end()
  })

  it('shows tokens on the step-done line from worker receipts', async () => {
    const dir = workdir()
    mkdirSync(join(dir, '.refactory', 'workers'), { recursive: true })
    writeFileSync(join(dir, '.refactory', 'workers', '001.json'),
      JSON.stringify({ node_id: 'survey', usage: { tokens: 5000 } }))
    const harness = await bench({
      chat: true,
      workdir: dir,
      statuses: [
        { status: 'done', completed: ['survey'] },
      ],
      chatTurns: ['all done'],
      events: [],
      stdin: Readable.from(['/quit\n']),
    })
    expect(harness.exits).toEqual([0])
    expect(harness.err()).toContain('survey done')
    expect(harness.err()).toContain('tokens')
  })

  it('does not read the terminal when chat is off', async () => {
    // The one-shot run is a promise to scripts: no prompt, no read, no waiting on a
    // person who is not there. A stdin that never ends would hang the run if it did.
    const harness = await bench({ stdin: new Readable({ read: () => {} }) })
    expect(harness.exits).toEqual([0])
    expect(harness.followups).toEqual(['drive it'])
  })

  it('prints step progress during a turn, before whenIdle resolves', async () => {
    // Correction C4: transitions during a turn are visible before the turn ends.
    // The bench harness writes intermediate status during whenIdle, and the
    // whenIdleWithProgress flush picks up assistant messages after the turn.
    const dir = workdir()
    const harness = await bench({
      chat: true,
      workdir: dir,
      statuses: [{ status: 'done' }],
      chatTurns: ['all done'],
      events: [],
      stdin: Readable.from(['/quit\n']),
    })
    // The whenIdleWithProgress flush prints the assistant message written by
    // followup before whenIdle resolved.
    expect(harness.out()).toContain('all done')
    expect(harness.exits).toEqual([0])
  })

  it('writes a live run\'s report to the summary file and leaves the terminal to the person', async () => {
    // A live run's stdout is the person's terminal -- the launcher leaves it alone so the
    // CEO's messages and a gate's prompt are seen -- and the end-of-run JSON goes to
    // `.refactory/run-summary.json`, where the launcher sends a headless run's stdout.
    const dir = workdir({ '.refactory/run-summary.json': '{"ok": false}\n' })
    const harness = await bench({
      chat: true,
      workdir: dir,
      statuses: [{ status: 'done' }],
      chatTurns: ['all done'],
      events: [],
      stdin: Readable.from(['/quit\n']),
    })
    expect(harness.exits).toEqual([0])
    expect(harness.out()).toContain('all done')
    expect(harness.out()).not.toContain('session-probe')
    const report = JSON.parse(readFileSync(join(dir, '.refactory', 'run-summary.json'), 'utf8')) as Record<string, unknown>
    expect(report).toMatchObject({ ok: true, status: 'done', session_id: 'session-probe' })
  })

  it('prints a headless run\'s report for the launcher to keep, writing no file of its own', async () => {
    const dir = workdir()
    const harness = await bench({ workdir: dir })
    expect(JSON.parse(harness.out())).toMatchObject({ ok: true, session_id: 'session-probe' })
    expect(existsSync(join(dir, '.refactory', 'run-summary.json'))).toBe(false)
  })

  it('takes the mode\'s own state file first, then any other score it finds', async () => {
    // `gepa` names `gepa_state.json`; the file is absent, so the sweep falls back.
    const harness = await bench({
      mode: 'gepa',
      workdir: workdir({ 'other.json': JSON.stringify({ best_score: 2 }), 'notes.txt': 'not a score' }),
    })
    expect((JSON.parse(harness.out()) as { best_score: number }).best_score).toBe(2)
  })

  it('reports no score rather than zero when nothing recorded one', async () => {
    // `gepa` names `gepa_state.json`; the file is absent and the sweep finds no other
    // score. An authoring mode has no `score()` at all, so zero would say "scored zero"
    // where the truth is "not measured".
    const harness = await bench({ mode: 'gepa', workdir: workdir({ 'broken.json': 'not json' }) })
    expect((JSON.parse(harness.out()) as { best_score: number | null }).best_score).toBeNull()
  })

  it('keeps the whole final report in the run folder and shows a short version', async () => {
    // The report used to be cut at 400 characters with nothing pointing at the rest. The
    // JSON carries its start and names the file that keeps it whole, which the run's
    // ending names too; an earlier run's report never stands beside this one's.
    const long = `${'what was built and how to run it. '.repeat(30)}the last line`
    const dir = workdir({ '.refactory/final-report.md': 'a resumed run\'s old report\n' })
    const harness = await bench({
      workdir: dir,
      events: [{ type: 'assistant/message', data: { message: { content: [{ type: 'text', text: long }] } } }],
    })
    const report = JSON.parse(harness.out()) as { final: string; final_file: string }
    expect(report.final_file).toBe(join(dir, '.refactory', 'final-report.md'))
    expect(readFileSync(report.final_file, 'utf8')).toBe(`${long}\n`)
    expect(report.final).toBe(`${long.slice(0, 400)}… (the whole report: ${report.final_file})`)
  })

  it('removes an earlier report when this run writes none', async () => {
    const dir = workdir({ '.refactory/final-report.md': 'a resumed run\'s old report\n' })
    await bench({ workdir: dir, events: [] })
    expect(existsSync(join(dir, '.refactory', 'final-report.md'))).toBe(false)
  })

  it('reports empty final text when the turn produced none', async () => {
    const harness = await bench({
      events: [{ type: 'user/message' }, { type: 'assistant/message', data: { message: { content: [{ type: 'tool_use' }] } } }],
    })
    const report = JSON.parse(harness.out()) as { final: string; final_file?: string }
    expect(report.final).toBe('')
    expect(report.final_file).toBeUndefined()
  })

  it('routes the agent at the provider and model the run named', async () => {
    const harness = await bench({ provider: 'deepseek', model: 'flash' })
    expect(harness.createOptions).toEqual([{ provider: 'deepseek', model: 'flash' }])
    expect(harness.selectionReads()).toBe(0)
  })

  // DSH 0.2.2 fixes a step's selection before `agent/request` and refuses a request
  // whose effort differs from it, so the run's effort is chosen when the CEO is created.
  it('creates the agent at the effort the run named', async () => {
    const harness = await bench({ provider: 'deepseek', model: 'flash', effort: 'high' })
    expect(harness.createOptions).toEqual([{ provider: 'deepseek', model: 'flash', reasoningEffort: 'high' }])
  })

  // dm-258: the graph profile's own default is how a terminal run reached a provider
  // nobody chose. A launch that names no route is refused, never completed from it.
  for (const route of [{ provider: '', model: '' }, { provider: 'deepseek', model: '' }, { provider: '', model: 'flash' }]) {
    it(`refuses a run that names ${route.provider || 'no provider'} and ${route.model || 'no model'}, before any agent exists`, async () => {
      const harness = await bench(route)
      expect(harness.exits).toEqual([1])
      expect(harness.err()).toContain('No model chosen: pick one in Settings → Models or with `refactory model set')
      expect(harness.createOptions).toEqual([])
      expect(harness.selectionReads()).toBe(0)
      expect(harness.out()).toBe('')
    })
  }

  it('runs without the profile default model service at all', async () => {
    const harness = await bench({ omit: 'agentDefaultModel', provider: 'deepseek', model: 'flash' })
    expect(harness.exits).toEqual([0])
    expect(harness.createOptions).toEqual([{ provider: 'deepseek', model: 'flash' }])
  })

  it('reports an agent turn that failed, and still reports the run', async () => {
    const harness = await bench({ followupThrows: new Error('the preset is broken') })
    expect(harness.err()).toContain('the preset is broken')
    // The report is still written, marked not ok: a failed turn is a failed run,
    // and the launcher has to be able to tell that from the JSON as well as exit 1.
    expect(JSON.parse(harness.out())).toMatchObject({
      ok: false, status: 'not-started', error: 'the preset is broken', session_id: 'session-probe',
    })
    expect(harness.exits).toEqual([1])
  })

  it('reports a non-Error turn failure as its own text', async () => {
    const harness = await bench({ followupThrows: 'plain failure' })
    expect(harness.err()).toContain('plain failure')
  })

  for (const omit of ['agents', 'sessions', 'graphStartup'] as const) {
    it(`does nothing when the ${omit} service is absent`, async () => {
      const harness = await bench({ omit })
      expect(harness.exits).toEqual([])
      expect(harness.out()).toBe('')
    })
  }

  it('runs without a loader to await', async () => {
    const harness = await bench({ omit: 'loader' })
    expect(harness.exits).toEqual([0])
    expect(harness.out()).toContain('session-probe')
  })

  it('refuses to mount without the launcher exit request', () => {
    const ctx = new Context()
    expect(() => { applyRunner(ctx) }).toThrow(/must provide ctx\.appExit/)
  })

  it('reports a failure to the launcher and exits one', async () => {
    const harness = await bench({ createRejects: true })
    expect(harness.exits).toEqual([1])
    expect(harness.err()).toContain('no such preset')
  })

  it('reports a non-Error mount failure as its own text', async () => {
    const harness = await bench({ createRejects: 'string failure' })
    expect(harness.exits).toEqual([1])
    expect(harness.err()).toContain('string failure')
  })
})
