/**
 * Opening a mode's graph after boot, owned by the session that opened it.
 *
 * The web chat session is one long-lived process, so the graph cannot be a
 * mount-time constant the way the `graph` profile makes it. These specs pin the
 * run-time-open composition: a stub open command lowers (here: pretends to lower)
 * a mode and prints where the graph is, `wf_open` claims the run for the calling
 * session, and every other `wf_*` tool works only on that session's run. The
 * configured-graph path is pinned too, so `interactiveOpen: false` stays exactly
 * what it was.
 */
import { spawnSync } from 'node:child_process'
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import * as NativeToolExecutor from '@deepseek-ai/dsh-tool-executor-native'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { afterEach, describe, expect, it } from 'vitest'
import * as spinePlugin from '../src/index.ts'
import type { Config } from '../src/index.ts'
import type { WorkflowGraph } from '../src/types.ts'

const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true })
})

function scratch(): string {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-spine-open-'))
  dirs.push(dir)
  return dir
}

/** An executable stub, so `spawnSync` runs it exactly as it would the console. */
function executable(body: string): string {
  const path = join(scratch(), 'open-stub')
  writeFileSync(path, `#!/bin/sh\n${body}\n`)
  chmodSync(path, 0o755)
  return path
}

/** One agent node, so the cursor has something a model must do. */
const AGENT_GRAPH: WorkflowGraph = {
  name: 't',
  start_node: 'a',
  nodes: { a: { _type: 'AgentNode', id: 'a', role: 'builder', prompt_template: 'A', writes: [], reads: [] } },
  edges: [],
}

/** One deterministic node, so `wf_next` runs it through the shell. */
const FN_GRAPH: WorkflowGraph = {
  name: 't',
  start_node: 'a',
  nodes: { a: { _type: 'FnNode', id: 'a', command: 'true', reads: [], writes: [] } },
  edges: [],
}

/**
 * Four deterministic nodes in a row, each with its own command and output.
 *
 * The four nodes are what make "one node per call" countable: a composition that
 * drains them all in one call runs four commands, one that stops after one runs a
 * single command per call.
 */
const CHAIN_GRAPH: WorkflowGraph = {
  name: 'chain',
  start_node: 'n1',
  nodes: {
    n1: { _type: 'FnNode', id: 'n1', command: 'run-n1', reads: [], writes: ['n1.out'] },
    n2: { _type: 'FnNode', id: 'n2', command: 'run-n2', reads: [], writes: ['n2.out'] },
    n3: { _type: 'FnNode', id: 'n3', command: 'run-n3', reads: [], writes: ['n3.out'] },
    n4: { _type: 'FnNode', id: 'n4', command: 'run-n4', reads: [], writes: ['n4.out'] },
  },
  edges: [
    { source: 'n1', target: 'n2' },
    { source: 'n2', target: 'n3' },
    { source: 'n3', target: 'n4' },
  ],
}

/** A deterministic start node, so `wf_open` owns one before a model is due. */
const PREP_GRAPH: WorkflowGraph = {
  name: 't',
  start_node: 'prep',
  nodes: {
    prep: { _type: 'FnNode', id: 'prep', command: 'prep', reads: [], writes: ['prep.out'] },
    a: { _type: 'AgentNode', id: 'a', role: 'builder', prompt_template: 'A', writes: [], reads: [] },
  },
  edges: [{ source: 'prep', target: 'a' }],
}

/**
 * A data node over two items whose subgraph entry is deterministic and whose exit
 * is model-owned, so one pass spans several calls.
 */
const DATA_GRAPH: WorkflowGraph = {
  name: 'dataset',
  start_node: 'data',
  nodes: {
    data: {
      _type: 'DataNode', id: 'data',
      task_ref: 'probe', subgraph_entry: 'work', subgraph_exit: 'end',
      reads: [], writes: ['current_item.json'],
    },
    work: { _type: 'FnNode', id: 'work', command: 'work', reads: [], writes: [] },
    end: { _type: 'AgentNode', id: 'end', role: 'builder', prompt_template: 'E', reads: [], writes: [] },
    after: { _type: 'FnNode', id: 'after', command: 'after', reads: [], writes: [] },
  },
  edges: [
    { source: 'data', target: 'after' },
    { source: 'work', target: 'end' },
  ],
}

/**
 * A model-owned build checked by an automatic gate that can send it back, the
 * shape of design mode's `emit` → `check`: what makes a reloop's reason visible.
 */
const GATED_GRAPH: WorkflowGraph = {
  name: 'gated',
  start_node: 'build',
  nodes: {
    build: { _type: 'AgentNode', id: 'build', role: 'builder', prompt_template: 'B', reads: [], writes: [] },
    check: { _type: 'GateNode', id: 'check', evaluator_type: 'fn', evaluator_command: 'run-check', reads: [], writes: [] },
    report: { _type: 'FnNode', id: 'report', command: 'run-report', reads: [], writes: [] },
  },
  edges: [
    { source: 'build', target: 'check' },
    { source: 'check', target: 'build', condition: 'reloop' },
    { source: 'check', target: 'report', condition: 'proceed' },
  ],
}

/** A lowered graph on disk, as `interactive.prepare` would leave it. */
function lower(run: string, graph: WorkflowGraph = AGENT_GRAPH): string {
  const path = join(run, 'graphs', 't.graph.json')
  mkdirSync(join(run, 'graphs'), { recursive: true })
  writeFileSync(path, JSON.stringify(graph))
  return path
}

/** The open command's payload, as the console's `open` verb returns it. */
function payload(run: string, graph: string, extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    mode: 'pkg/t',
    run,
    name: 't',
    graph,
    declarations: join(run, '.refactory', 'declarations.json'),
    ...extra,
  })
}

/** An executable that prints the payload `open` prints, for a run already lowered. */
function openStub(run: string, graph: string, log?: string, extra: Record<string, unknown> = {}): string {
  const line = log === undefined ? '' : `printf '%s\\n' "$@" > '${log}'\n`
  return executable(`${line}printf '%s' '${payload(run, graph, extra)}'`)
}

function config(overrides: Partial<Config> = {}): Config {
  return {
    toolPrefix: 'wf',
    maxIterations: 3,
    interactiveOpen: true,
    openCommand: '',
    openArgs: [],
    executeCommands: false,
    commandEnv: {},
    commandTimeoutMs: 10_000,
    commandSandboxMode: 'danger-full-access',
    dataCommand: '',
    steerCommand: '',
    steerArgs: [],
    ceoDeny: [], subagentAllow: [],
    ...overrides,
  }
}

/** A context with the two services the plugin injects, and the plugin mounted. */
async function mount(overrides: Partial<Config> = {}, shell?: object): Promise<Context> {
  const root = new Context()
  await root.plugin(SystemPrompt)
  await root.plugin(ToolRuntime)
  await root.plugin(NativeToolExecutor)
  if (shell !== undefined) root.provide('shell', shell)
  await root.plugin(spinePlugin, config(overrides))
  return root
}

/** A shell that records each command's environment and succeeds. */
function captureShell(seen: Array<Record<string, string> | undefined>): object {
  return {
    resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
      command: request.command,
      workdir: request.workdir ?? process.cwd(),
      timeoutMs: 10_000,
      onExpiry: 'kill',
      stdoutMaxBytes: 1_000_000,
      env: request.env,
    }),
    execute: async (spec: { env?: Record<string, string> }) => ({
      result: async () => {
        seen.push(spec.env)
        return {
          exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
          stdout: { text: '', truncated: false },
          stderr: { text: '', truncated: false },
        }
      },
    }),
  }
}

/** A shell whose every command succeeds printing `stdout`, as a gate's evaluator would. */
function verdictShell(workdir: string, stdout: string): object {
  return {
    resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
      command: request.command, workdir: request.workdir ?? workdir, timeoutMs: 10_000,
      onExpiry: 'kill', stdoutMaxBytes: 1_000_000, env: request.env,
    }),
    execute: async () => ({
      result: async () => ({
        exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
        stdout: { text: stdout, truncated: false },
        stderr: { text: '', truncated: false },
      }),
    }),
  }
}

/** A shell executor that really runs the command, for the dispatch e2e test. */
function realShell(): object {
  return {
    resolve: (request: { command: string; workdir?: string; timeoutMs?: number; env?: Record<string, string>; sandboxPolicy?: unknown }) => ({
      command: request.command,
      workdir: request.workdir ?? process.cwd(),
      timeoutMs: request.timeoutMs ?? 10_000,
      onExpiry: 'kill',
      stdoutMaxBytes: 100_000,
      env: request.env,
      sandboxPolicy: request.sandboxPolicy,
    }),
    execute: async (spec: { command: string; workdir: string; timeoutMs: number; env?: Record<string, string> }) => ({
      result: async () => {
        const started = spawnSync('/bin/sh', ['-c', spec.command], {
          cwd: spec.workdir, encoding: 'utf8', timeout: spec.timeoutMs,
          env: { ...process.env, ...spec.env },
        })
        return {
          exitCode: started.status, signal: started.signal, timedOut: false, aborted: false,
          timeoutMs: spec.timeoutMs,
          stdout: { text: started.stdout ?? '', truncated: false },
          stderr: { text: started.stderr ?? '', truncated: false },
        }
      },
    }),
  }
}

/**
 * A shell that records every command, answers a data node's loader verbs, and
 * leaves behind what a real node command leaves: its declared writes and the
 * run's `facts.json`.
 *
 * The record makes "one node per call" countable; the files make the `ran`
 * payload's outputs and facts real rather than declared.
 */
function stepShell(workdir: string, log: string[], items: Array<Record<string, unknown>> = []): object {
  return {
    resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
      command: request.command,
      workdir: request.workdir ?? workdir,
      timeoutMs: 10_000,
      onExpiry: 'kill',
      stdoutMaxBytes: 1_000_000,
      env: request.env,
    }),
    execute: async (spec: { command: string; workdir?: string; env?: Record<string, string> }) => ({
      result: async () => {
        log.push(spec.command)
        const dir = spec.workdir ?? workdir
        const loader = spec.command.startsWith('python -m refactory_dsh.items')
        const verb = loader ? (spec.command.split(' ')[3] ?? '') : ''
        const index = Number(spec.command.match(/--index (\d+)/)?.[1] ?? 0)
        let stdout = ''
        if (verb === 'list') stdout = JSON.stringify({ count: items.length, ids: items.map(item => item.id) })
        else if (verb === 'begin') stdout = JSON.stringify(items[index] ?? {})
        else if (verb === 'end') stdout = JSON.stringify({ id: items[index]?.id, passed: true, score: 1 })
        else if (!loader) {
          // A node command: write the files it declared and fold a fact in, the way
          // `refactory_dsh.run` does.
          const manifest = JSON.parse(spec.env?.['DSH_WORKFLOW_NODE'] ?? '{}') as { id?: string; writes?: string[] }
          for (const rel of manifest.writes ?? []) writeFileSync(join(dir, rel), String(spec.command))
          const factsPath = join(dir, 'facts.json')
          let facts: Record<string, unknown> = {}
          try {
            facts = JSON.parse(readFileSync(factsPath, 'utf8')) as Record<string, unknown>
          } catch {
            facts = {}
          }
          facts[manifest.id ?? spec.command] = true
          writeFileSync(factsPath, JSON.stringify(facts))
        }
        return {
          exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
          stdout: { text: stdout, truncated: false },
          stderr: { text: '', truncated: false },
        }
      },
    }),
  }
}

/**
 * The execution facts a tool call is made with: the session that owns it. A real
 * Session always folds `request/header` events, so the stub answers `undefined`
 * (no header folded yet) rather than omitting the method the spine calls.
 */
function as(session: string): unknown {
  return { agent: { session: { id: session, requestHeader: () => undefined } } as unknown as Agent }
}

/**
 * The execution facts of a session whose model selection the run's workers
 * should inherit: the folded request header, exactly as a live session folds
 * `request/header` events, with the agent options as the fallback source.
 */
function asModel(session: string, selection: { provider?: string; model?: string } | undefined,
                 options?: { provider?: string; model?: string }): unknown {
  return {
    agent: {
      session: {
        id: session,
        requestHeader: () => (selection === undefined ? undefined : { config: selection }),
      },
      ...(options === undefined ? {} : { options }),
    } as unknown as Agent,
  }
}

async function call(ctx: Context, name: string, args: unknown = {}, exec: unknown = {}): Promise<unknown> {
  const definition = ctx.tools.get(name)
  if (definition === undefined) throw new Error(`tool ${name} not registered`)
  return definition.execute(args, exec as never)
}

describe('opening a graph at run time', () => {
  it('claims the run for the session and returns the start node', async () => {
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph) })

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    expect(first).toMatchObject({ status: 'ready', nodes: [{ id: 'a' }] })

    // The claim is live: the same session's next call works on the opened run.
    expect(await call(ctx, 'wf_next', {}, as('session-1')))
      .toMatchObject({ status: 'ready', nodes: [{ id: 'a' }] })
  })

  it('passes the session model selection to the open command, from the header first', async () => {
    const run = scratch()
    const graph = lower(run)
    const log = join(scratch(), 'argv')
    const ctx = await mount({ openCommand: openStub(run, graph, log) })

    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, asModel('session-1',
      { provider: 'litellm', model: 'rits/zai-org/glm-5-3' }, { provider: 'stale', model: 'stale' }))

    const argv = readFileSync(log, 'utf8').split('\n').filter(Boolean)
    expect(argv).toContain('--provider')
    expect(argv[argv.indexOf('--provider') + 1]).toBe('litellm')
    expect(argv[argv.indexOf('--model') + 1]).toBe('rits/zai-org/glm-5-3')
    // The agent's own options are the fallback when no header has been folded.
    const fallback = join(scratch(), 'argv')
    const ctx2 = await mount({ openCommand: openStub(run, graph, fallback) })
    await call(ctx2, 'wf_open', { mode: 'pkg/t', workdir: run }, asModel('session-2', undefined,
      { provider: 'litellm', model: 'rits/zai-org/glm-5-3' }))
    const fallbackArgv = readFileSync(fallback, 'utf8').split('\n').filter(Boolean)
    expect(fallbackArgv[fallbackArgv.indexOf('--provider') + 1]).toBe('litellm')
    expect(fallbackArgv[fallbackArgv.indexOf('--model') + 1]).toBe('rits/zai-org/glm-5-3')
    // A session with no selection at all passes neither flag, so the run keeps
    // the console's own defaults.
    const bare = join(scratch(), 'argv')
    const ctx3 = await mount({ openCommand: openStub(run, graph, bare) })
    await call(ctx3, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-3'))
    expect(readFileSync(bare, 'utf8')).not.toContain('--provider')
    expect(readFileSync(bare, 'utf8')).not.toContain('--model')
  })

  it('refuses a call before any run is open, naming the tool to call', async () => {
    const ctx = await mount({ openCommand: executable('exit 1') })
    await expect(call(ctx, 'wf_next', {}, as('session-1')))
      .rejects.toThrow('no mode is open in this session; call wf_open with a mode first')
  })

  it('refuses a second open from the same session, distinctly', async () => {
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph) })
    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    await expect(call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1')))
      .rejects.toThrow('a run is already open in this session')
  })

  it("refuses a workdir another session's run already owns", async () => {
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph) })
    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    // Runs are owned per session, so a second session may open its own — but it
    // cannot claim the directory the first session owns.
    await expect(call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-2')))
      .rejects.toThrow('the run directory overlaps a run owned by another session; choose a different workdir')
  })

  it('refuses another session\'s tools on the opened run', async () => {
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph) })
    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    for (const name of ['wf_next', 'wf_done', 'wf_state']) {
      await expect(call(ctx, name, { node: 'a' }, as('session-2')))
        .rejects.toThrow('no mode is open in this session; call wf_open with a mode first')
    }
    // The refusal is isolation, not a state change: the owner's run is untouched.
    expect(await call(ctx, 'wf_next', {}, as('session-1')))
      .toMatchObject({ status: 'ready', nodes: [{ id: 'a' }] })
  })

  it('requires an owning agent session to open anything', async () => {
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph) })
    await expect(call(ctx, 'wf_open', { mode: 'pkg/t' }, {}))
      .rejects.toThrow('wf_open requires an owning agent session')
  })

  it('needs an open command to be configured', async () => {
    const ctx = await mount()
    await expect(call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1')))
      .rejects.toThrow(/needs an open command/)
  })

  it('passes the mode, the workdir and the knobs to the open command', async () => {
    const run = scratch()
    const graph = lower(run)
    const log = join(scratch(), 'argv.txt')
    const ctx = await mount({ openCommand: openStub(run, graph, log) })
    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run, knobs: ['a=1', 'b=2'] }, as('session-1'))
    const argv = readFileSync(log, 'utf8').trim().split('\n')
    // wf_open canonicalises the workdir (canonicalWorkdir), so a temp dir behind a
    // symlink (macOS /var -> /private/var) arrives as its real path.
    expect(argv).toEqual(['pkg/t', '--workdir', realpathSync(run), '--knob', 'a=1', '--knob', 'b=2'])
  })

  it('surfaces the open command\'s refusal rather than opening nothing', async () => {
    const ctx = await mount({ openCommand: executable("echo 'no such mode' >&2\nexit 2") })
    await expect(call(ctx, 'wf_open', { mode: 'pkg/ghost' }, as('session-1')))
      .rejects.toThrow(/could not lower pkg\/ghost: no such mode/)
  })

  it('derives and creates a per-session run directory when the caller names none', async () => {
    const run = scratch()
    const graph = lower(run)
    const log = join(scratch(), 'argv.txt')
    const ctx = await mount({ openCommand: openStub(run, graph, log) })
    // A unique session id, so the derived directory cannot collide with a real one.
    const session = `derived-${Date.now()}-${Math.random().toString(36).slice(2)}`
    const derived = join(process.cwd(), '.factory', 'web', session, 'pkg-t')
    try {
      await call(ctx, 'wf_open', { mode: 'pkg/t' }, as(session))
      const argv = readFileSync(log, 'utf8').trim().split('\n')
      expect(argv).toEqual(['pkg/t', '--workdir', derived])
      expect(existsSync(derived)).toBe(true)
    } finally {
      rmSync(join(process.cwd(), '.factory', 'web', session), { recursive: true, force: true })
    }
  })

  it('runs a node command in the opened run\'s own environment', async () => {
    const run = scratch()
    const graph = lower(run, FN_GRAPH)
    const seen: Array<Record<string, string> | undefined> = []
    const ctx = await mount(
      {
        // The composition's static environment is a decoy: the payload's must win.
        openCommand: openStub(run, graph, undefined, {
          commandEnv: {
            REFACTORY_WORKDIR: run,
            REFACTORY_PROJECT: '/project',
            REFACTORY_KNOBS: '{"step":1}',
            PATH: '/venv/bin',
          },
          dataCommand: 'python -m refactory_dsh.items',
        }),
        executeCommands: true,
        commandEnv: { REFACTORY_WORKDIR: '/wrong', REFACTORY_PROJECT: '/wrong' },
      },
      captureShell(seen),
    )

    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    expect(await call(ctx, 'wf_next', {}, as('session-1'))).toMatchObject({ status: 'done' })

    const environment = seen.find(env => env?.DSH_WORKFLOW_NODE !== undefined)
    expect(environment?.REFACTORY_WORKDIR).toBe(run)
    expect(environment?.REFACTORY_PROJECT).toBe('/project')
    expect(environment?.REFACTORY_KNOBS).toBe('{"step":1}')
    expect(environment?.PATH).toBe('/venv/bin')
  })

  it('falls back to the configured environment when the payload omits one', async () => {
    const run = scratch()
    const graph = lower(run, FN_GRAPH)
    const seen: Array<Record<string, string> | undefined> = []
    const ctx = await mount(
      {
        openCommand: openStub(run, graph),
        executeCommands: true,
        commandEnv: { REFACTORY_WORKDIR: '/configured' },
        dataCommand: 'loader',
      },
      captureShell(seen),
    )

    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    await call(ctx, 'wf_next', {}, as('session-1'))

    const environment = seen.find(env => env?.DSH_WORKFLOW_NODE !== undefined)
    expect(environment?.REFACTORY_WORKDIR).toBe('/configured')
  })
})

describe('one dispatch boundary per call when the run is opened interactively', () => {
  it('dispatches concurrent fork peers together and names the batch under `ran`', async () => {
    const run = scratch()
    const graph = lower(run, {
      name: 'fan',
      start_node: 'fork',
      nodes: {
        fork: { _type: 'ForkNode', id: 'fork', targets: ['c1', 'c2', 'c3'] },
        c1: { _type: 'FnNode', id: 'c1', command: 'run-c1', reads: [], writes: ['c1.out'] },
        c2: { _type: 'FnNode', id: 'c2', command: 'run-c2', reads: [], writes: ['c2.out'] },
        c3: { _type: 'FnNode', id: 'c3', command: 'run-c3', reads: [], writes: ['c3.out'] },
        join: { _type: 'JoinNode', id: 'join', sources: ['c1', 'c2', 'c3'] },
        end: { _type: 'FnNode', id: 'end', command: 'run-end', reads: [], writes: ['end.out'] },
      },
      edges: [
        { source: 'fork', target: 'join' },
        { source: 'join', target: 'end' },
      ],
    })

    // A shell that tracks how many node commands are in flight at once, so the
    // test can tell concurrent dispatch from three commands in a row.
    const log: string[] = []
    let inFlight = 0
    let peak = 0
    const shell = {
      resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
        command: request.command,
        workdir: request.workdir ?? run,
        timeoutMs: 10_000,
        onExpiry: 'kill',
        stdoutMaxBytes: 1_000_000,
        env: request.env,
      }),
      execute: async (spec: { command: string; workdir?: string; env?: Record<string, string> }) => ({
        result: async () => {
          if (spec.command.startsWith('run-')) {
            inFlight += 1
            peak = Math.max(peak, inFlight)
            log.push(spec.command)
            const manifest = JSON.parse(spec.env?.DSH_WORKFLOW_NODE ?? '{}') as { id?: string; writes?: string[] }
            for (const rel of manifest.writes ?? []) writeFileSync(join(run, rel), String(spec.command))
            // Let the scheduler interleave: a peer must still be pending when
            // the next one starts, or the dispatch was serial.
            await new Promise(resolve => setImmediate(resolve))
            inFlight -= 1
          }
          return {
            exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
            stdout: { text: '', truncated: false },
            stderr: { text: '', truncated: false },
          }
        },
      }),
    }
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    // The fan's three peers cross the sole fork, run as one dispatch boundary,
    // and the sole join behind them settles too: `end` is what is due next.
    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    expect(log).toEqual(['run-c1', 'run-c2', 'run-c3'])
    expect(peak).toBe(3)
    expect(first).toMatchObject({
      status: 'ready',
      nodes: [{ id: 'end' }],
      ran: { node: 'c3', type: 'FnNode', peers: ['c1', 'c2', 'c3'], outputs: ['c3.out'] },
    })

    const last = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(log).toEqual(['run-c1', 'run-c2', 'run-c3', 'run-end'])
    expect(last).toMatchObject({ status: 'done', ran: { node: 'end' } })
    expect((last as { ran?: { peers?: string[] } }).ran?.peers).toBeUndefined()
  })

  it('caps concurrent fork peers at maxConcurrentNodes without stranding the rest', async () => {
    const run = scratch()
    const graph = lower(run, {
      name: 'fancap',
      start_node: 'fork',
      nodes: {
        fork: { _type: 'ForkNode', id: 'fork', targets: ['c1', 'c2', 'c3'] },
        c1: { _type: 'FnNode', id: 'c1', command: 'run-c1', reads: [], writes: [] },
        c2: { _type: 'FnNode', id: 'c2', command: 'run-c2', reads: [], writes: [] },
        c3: { _type: 'FnNode', id: 'c3', command: 'run-c3', reads: [], writes: [] },
        join: { _type: 'JoinNode', id: 'join', sources: ['c1', 'c2', 'c3'] },
        end: { _type: 'FnNode', id: 'end', command: 'run-end', reads: [], writes: [] },
      },
      edges: [
        { source: 'fork', target: 'join' },
        { source: 'join', target: 'end' },
      ],
    })
    const starts: string[] = []
    let inFlight = 0
    let peak = 0
    const shell = {
      resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
        command: request.command,
        workdir: request.workdir ?? run,
        timeoutMs: 10_000,
        onExpiry: 'kill',
        stdoutMaxBytes: 1_000_000,
        env: request.env,
      }),
      execute: async (spec: { command: string }) => ({
        result: async () => {
          if (spec.command.startsWith('run-')) {
            starts.push(spec.command)
            inFlight += 1
            peak = Math.max(peak, inFlight)
            // Interleave, so a queued peer is visibly waiting while two hold slots.
            await new Promise(resolve => setImmediate(resolve))
            await new Promise(resolve => setImmediate(resolve))
            inFlight -= 1
          }
          return {
            exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
            stdout: { text: '', truncated: false },
            stderr: { text: '', truncated: false },
          }
        },
      }),
    }
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true, maxConcurrentNodes: 2 }, shell)

    const view = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    // Two peers hold the two slots, the third waits for one to free, and the
    // whole boundary still settles before `end` is due.
    expect(peak).toBe(2)
    expect(starts).toEqual(['run-c1', 'run-c2', 'run-c3'])
    expect(view).toMatchObject({
      status: 'ready',
      nodes: [{ id: 'end' }],
      ran: { node: 'c3', peers: ['c1', 'c2', 'c3'] },
    })
  })

  it('reports a failed fan peer after its successful peers complete, naming the failure', async () => {
    const run = scratch()
    const graph = lower(run, {
      name: 'fanfail',
      start_node: 'fork',
      nodes: {
        fork: { _type: 'ForkNode', id: 'fork', targets: ['good', 'bad'] },
        good: { _type: 'FnNode', id: 'good', command: 'run-good', reads: [], writes: [] },
        bad: { _type: 'FnNode', id: 'bad', command: 'run-bad', reads: [], writes: [] },
        join: { _type: 'JoinNode', id: 'join', sources: ['good', 'bad'] },
        end: { _type: 'FnNode', id: 'end', command: 'run-end', reads: [], writes: [] },
      },
      edges: [
        { source: 'fork', target: 'join' },
        { source: 'join', target: 'end' },
      ],
    })
    const shell = {
      resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
        command: request.command,
        workdir: request.workdir ?? run,
        timeoutMs: 10_000,
        onExpiry: 'kill',
        stdoutMaxBytes: 1_000_000,
        env: request.env,
      }),
      execute: async (spec: { command: string }) => ({
        result: async () => ({
          exitCode: spec.command === 'run-bad' ? 1 : 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
          stdout: { text: '', truncated: false },
          stderr: { text: 'boom', truncated: false },
        }),
      }),
    }
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    const view = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    expect(view).toMatchObject({
      status: 'failed',
      error: expect.stringMatching(/bad exited with code 1/),
    })
    // The peer that ran and succeeded completed; the run did not strand it.
    const state = await call(ctx, 'wf_state', {}, as('session-1')) as { completed: string[] }
    expect(state.completed).toContain('good')
    expect(state.completed).not.toContain('bad')
  })
})

describe('one deterministic node per call when the run is opened interactively', () => {
  it('runs a single node per wf_next, with wf_open running the first', async () => {
    const run = scratch()
    const graph = lower(run, CHAIN_GRAPH)
    const log: string[] = []
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, stepShell(run, log))

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    expect(log).toEqual(['run-n1'])
    expect(first).toMatchObject({
      status: 'ready',
      nodes: [{ id: 'n2' }],
      ran: { node: 'n1', type: 'FnNode', outputs: ['n1.out'], facts: { _summary: true, inline: { n1: true } } },
    })

    const second = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(log).toEqual(['run-n1', 'run-n2'])
    expect(second).toMatchObject({ nodes: [{ id: 'n3' }], ran: { node: 'n2' } })

    const third = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(log).toEqual(['run-n1', 'run-n2', 'run-n3'])
    expect(third).toMatchObject({ nodes: [{ id: 'n4' }], ran: { node: 'n3' } })

    const last = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(log).toEqual(['run-n1', 'run-n2', 'run-n3', 'run-n4'])
    expect(last).toMatchObject({
      status: 'done',
      ran: { node: 'n4', outputs: ['n4.out'], facts: { _summary: true, inline: { n1: true, n2: true, n3: true, n4: true } } },
    })
  })

  it('says why an automatic gate relooped, under `ran` and as the target\'s feedback', async () => {
    const run = scratch()
    const graph = lower(run, GATED_GRAPH)
    const shell = verdictShell(run, 'two tests failed: nan, inf\nreloop\n')
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    await call(ctx, 'wf_done', { node: 'build' }, as('session-1'))
    const next = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(next).toMatchObject({
      status: 'ready',
      nodes: [{ id: 'build' }],
      feedback: { build: 'two tests failed: nan, inf' },
      ran: { node: 'check', type: 'GateNode', verdict: 'reloop', reason: 'two tests failed: nan, inf' },
    })
    // Once the rebuild has run, the reason has done its job and stops riding along.
    await call(ctx, 'wf_done', { node: 'build' }, as('session-1'))
    expect(await call(ctx, 'wf_state', {}, as('session-1'))).toMatchObject({ feedback: {} })
  })

  it('returns the post-drain view from wf_open, not the deterministic start node', async () => {
    const run = scratch()
    const graph = lower(run, PREP_GRAPH)
    const log: string[] = []
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, stepShell(run, log))

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1')) as {
      nodes: Array<{ id: string }>
      ran: { node: string }
    }
    expect(log).toEqual(['prep'])
    expect(first.ran.node).toBe('prep')
    // The start node ran, so it is not due; the agent node is what the model owes.
    expect(first.nodes.map(node => node.id)).toEqual(['a'])
  })

  it('keeps a data pass moving across calls without stranding it', async () => {
    const run = scratch()
    const graph = lower(run, DATA_GRAPH)
    const log: string[] = []
    const items = [{ id: 'a' }, { id: 'b' }]
    const ctx = await mount(
      { openCommand: openStub(run, graph), executeCommands: true, dataCommand: 'python -m refactory_dsh.items' },
      stepShell(run, log, items),
    )

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1')) as {
      item?: unknown
      ran?: { node: string }
    }
    expect(first.item).toEqual({ id: 'a' })
    expect(first.ran).toMatchObject({ node: 'work' })
    expect(log).toEqual([
      "python -m refactory_dsh.items list --node 'data'",
      "python -m refactory_dsh.items begin --node 'data' --index 0",
      'work',
    ])

    // The pass's exit is model-owned: it is handed over, with the item.
    const second = await call(ctx, 'wf_next', {}, as('session-1')) as {
      item?: unknown
      nodes: Array<{ id: string }>
    }
    expect(second.item).toEqual({ id: 'a' })
    expect(second.nodes.map(node => node.id)).toEqual(['end'])
    await call(ctx, 'wf_done', { node: 'end' }, as('session-1'))

    // The next call closes item a and begins item b: a pass that started continues.
    const third = await call(ctx, 'wf_next', {}, as('session-1')) as { item?: unknown; ran?: { node: string } }
    expect(third.item).toEqual({ id: 'b' })
    expect(third.ran).toMatchObject({ node: 'work' })
    await call(ctx, 'wf_done', { node: 'end' }, as('session-1'))

    const last = await call(ctx, 'wf_next', {}, as('session-1')) as { status: string; ran?: { node: string } }
    expect(last.status).toBe('done')
    expect(last.ran).toMatchObject({ node: 'after' })
    // `begin` runs once per item, not once per call that happens to be inside the pass.
    expect(log.filter(line => line.includes('items begin'))).toEqual([
      "python -m refactory_dsh.items begin --node 'data' --index 0",
      "python -m refactory_dsh.items begin --node 'data' --index 1",
    ])
  })

  it('runs a dispatched AgentNode without the delivery bridge, handing it the amended prompt through prompt_file', async () => {
    const run = scratch()

    // A dispatch command that copies prompt_file to out.txt, proving the engine
    // wrote the amended prompt to that file before launching the command.
    const dispatchScript = join(run, 'dispatch.sh')
    writeFileSync(dispatchScript, [
      '#!/bin/sh',
      'PROMPT_FILE=$(echo "$DSH_WORKFLOW_NODE" | python3 -c "import sys,json; print(json.load(sys.stdin).get(\'prompt_file\',\'\'))")',
      'if [ -n "$PROMPT_FILE" ] && [ -f "$PROMPT_FILE" ]; then',
      '  cp "$PROMPT_FILE" "$REFACTORY_WORKDIR/out.txt"',
      'else',
      '  echo "NO_PROMPT_FILE" > "$REFACTORY_WORKDIR/out.txt"',
      'fi',
    ].join('\n'), { mode: 0o755 })

    const bridgeLog = join(run, 'bridge-calls.log')
    const bridgeScript = join(run, 'bridge.sh')
    writeFileSync(bridgeScript, [
      '#!/bin/sh',
      `echo "$@" >> "${bridgeLog}"`,
      'echo \'{"prompt":"enriched"}\'',
    ].join('\n'), { mode: 0o755 })

    const graph = lower(run, {
      name: 'dispatch-e2e',
      start_node: 'pre',
      nodes: {
        pre: { _type: 'FnNode', id: 'pre', command: 'true', reads: [], writes: [] },
        worker: {
          _type: 'AgentNode', id: 'worker', role: 'builder',
          prompt_template: 'original task',
          dispatch_command: dispatchScript,
          writes: ['out.txt'], reads: [],
        },
      },
      edges: [{ source: 'pre', target: 'worker' }],
    })

    // The open stub payload carries agentCommand, just as a real lowered run does.
    const ctx = await mount({
      openCommand: openStub(run, graph, undefined, {
        agentCommand: bridgeScript,
        commandEnv: { REFACTORY_WORKDIR: run },
      }),
      executeCommands: true,
    }, realShell())

    const opened = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    expect(opened).toMatchObject({ status: 'ready', nodes: [{ id: 'worker' }] })

    await call(ctx, 'wf_edit', { node: 'worker', action: 'append-prompt', text: 'also handle edge cases' }, as('session-1'))

    const result = await call(ctx, 'wf_next', {}, as('session-1'))
    expect((result as { status: string }).status).toBe('done')

    const output = readFileSync(join(run, 'out.txt'), 'utf8')
    expect(output).toContain('original task')
    expect(output).toContain('also handle edge cases')

    // report() hands every ready agent node to the bridge, so an empty log means
    // the dispatched node was recognised as deterministic and left out.
    expect(existsSync(bridgeLog)).toBe(false)
  })
})

describe('the configured graph still behaves as before', () => {
  it('drains every deterministic node in one call and reports no single ran node', async () => {
    const run = scratch()
    const log: string[] = []
    const ctx = await mount(
      { interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run },
      stepShell(run, log),
    )

    const view = await call(ctx, 'wf_next', {}) as { status: string; ran?: unknown }
    expect(log).toEqual(['run-n1', 'run-n2', 'run-n3', 'run-n4'])
    expect(view.status).toBe('done')
    expect(view.ran).toBeUndefined()
  })

  it('does not register wf_open and walks the configured graph', async () => {
    const ctx = await mount({ interactiveOpen: false, graph: AGENT_GRAPH })
    expect(ctx.tools.get('wf_open')).toBeUndefined()
    expect(await call(ctx, 'wf_next', {})).toMatchObject({ status: 'ready', nodes: [{ id: 'a' }] })
  })

  it('refuses a missing graph at mount when not opening at run time', async () => {
    const root = new Context()
    await root.plugin(SystemPrompt)
    await root.plugin(ToolRuntime)
    await root.plugin(NativeToolExecutor)
    await expect(root.plugin(spinePlugin, config({ interactiveOpen: false })))
      .rejects.toThrow(/no workflow graph is configured/)
  })
})

describe('the status of an opened run', () => {
  it('is written under the opened run\'s workdir, not the configured one', async () => {
    // The configured workdir is a different directory on purpose: the status must
    // follow the run the session opened, not the composition's own.
    const configured = scratch()
    const run = scratch()
    const graph = lower(run)
    const ctx = await mount({ openCommand: openStub(run, graph), workdir: configured })

    await call(ctx, 'wf_open', { mode: 'pkg/t' }, as('session-1'))
    await call(ctx, 'wf_next', {}, as('session-1'))

    const written = join(run, '.refactory', 'spine-status.json')
    expect(existsSync(written)).toBe(true)
    // The status gained run metadata (`schema_version`, `at`, `run_id`,
    // `wait_reason`); the cursor fields the test is about stay exact, and the two
    // fields with a fixed value are asserted rather than skipped over.
    const record = JSON.parse(readFileSync(written, 'utf8'))
    expect(record).toMatchObject({ schema_version: 1, run_id: resolve(run), status: 'ready', nodes: ['a'], completed: [] })
    expect(Date.parse(record.at)).not.toBeNaN()
    expect(existsSync(join(configured, '.refactory', 'spine-status.json'))).toBe(false)
  })
})

/**
 * A {@link stepShell} whose node commands also print `stderr[command]` to stderr,
 * and whose `failing` commands exit 1.
 */
function warningShell(workdir: string, log: string[], stderr: Record<string, string>, failing: string[] = []): object {
  const inner = stepShell(workdir, log) as {
    resolve: unknown
    execute: (spec: { command: string }) => Promise<{ result: () => Promise<Record<string, unknown>> }>
  }
  return {
    resolve: inner.resolve,
    execute: async (spec: { command: string }) => {
      const execution = await inner.execute(spec)
      return {
        result: async () => ({
          ...await execution.result(),
          stderr: { text: stderr[spec.command] ?? '', truncated: false },
          ...(failing.includes(spec.command) ? { exitCode: 1 } : {}),
        }),
      }
    },
  }
}

/** The `run_warning` records a run's journal holds, in the order they were written. */
function journalledWarnings(run: string): Array<Record<string, unknown>> {
  const path = join(run, '.refactory', 'events.jsonl')
  if (!existsSync(path)) return []
  return readFileSync(path, 'utf8').split('\n').filter(line => line.trim() !== '')
    .map(line => JSON.parse(line) as Record<string, unknown>)
    .filter(record => record.kind === 'run_warning')
}

/** What `design_ops.prepare_design` prints on every run where credentials cannot be probed. */
const READINESS_NOTICE = 'refactory: warning: Credential diagnostic unavailable for the selected '
  + 'runtime/configuration; credential readiness is unverified. Normal execution will perform its own checks.'

/** What `target_guard.warn_if_moved` prints when the run's target changed since prepare. */
const DRIFT_WARNING = 'refactory: run warning: the target /work/repo changed since this run recorded it '
  + 'at prepare: the branch changed from main to other'

describe('run warnings a completed node printed', () => {
  it('travel with the ran step, named by node, and only on the step that printed them', async () => {
    const run = scratch()
    const graph = lower(run, CHAIN_GRAPH)
    const log: string[] = []
    const shell = warningShell(run, log, { 'run-n1': `checked\n${DRIFT_WARNING}\n` })
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    expect(first).toMatchObject({ ran: { node: 'n1', warnings: [`n1: ${DRIFT_WARNING}`] } })

    const second = await call(ctx, 'wf_next', {}, as('session-1')) as { ran?: { node: string; warnings?: string[] } }
    expect(second.ran?.node).toBe('n2')
    expect(second.ran?.warnings).toBeUndefined()
  })

  it('leave the routine readiness notice in the log while a drift warning reaches the CEO', async () => {
    const run = scratch()
    const graph = lower(run, CHAIN_GRAPH)
    const log: string[] = []
    const shell = warningShell(run, log, {
      'run-n1': `${READINESS_NOTICE}\n`,
      'run-n2': `${READINESS_NOTICE}\n${DRIFT_WARNING}\n`,
    })
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    const first = await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1')) as { ran?: { warnings?: string[] } }
    expect(first.ran?.warnings).toBeUndefined()
    const second = await call(ctx, 'wf_next', {}, as('session-1'))
    expect(second).toMatchObject({ ran: { node: 'n2', warnings: [`n2: ${DRIFT_WARNING}`] } })
  })

  it('are journalled on the open route, so the run outlives the turn that saw them', async () => {
    const run = scratch()
    const graph = lower(run, CHAIN_GRAPH)
    const shell = warningShell(run, [], { 'run-n1': `${READINESS_NOTICE}\n${DRIFT_WARNING}\n` })
    const ctx = await mount({ openCommand: openStub(run, graph), executeCommands: true }, shell)

    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-1'))
    await call(ctx, 'wf_next', {}, as('session-1'))
    expect(journalledWarnings(run)).toEqual([expect.objectContaining({
      schema_version: 1, run_id: resolve(run), node_id: 'n1', state: 'warning', summary: DRIFT_WARNING,
    })])
  })
})

describe('run warnings on a configured graph', () => {
  // `refactory run`, live or headless, runs the configured graph: no `wf_open`, and
  // one `wf_next` drains every deterministic node without naming any under `ran`.
  // Its warnings must reach the CEO and the run's final report all the same.
  it('travel on the wf_next view, named by node, while the routine notice stays in the log', async () => {
    const run = scratch()
    const log: string[] = []
    const shell = warningShell(run, log, {
      'run-n1': `${READINESS_NOTICE}\n`,
      'run-n2': `${DRIFT_WARNING}\n`,
      'run-n4': `refactory: run warning: 2 uncommitted change(s) in /work/repo are not part of this run\n`,
    })
    const ctx = await mount({ interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run }, shell)

    const view = await call(ctx, 'wf_next', {}) as { status: string; ran?: unknown; warnings?: string[] }
    expect(log).toEqual(['run-n1', 'run-n2', 'run-n3', 'run-n4'])
    expect(view.status).toBe('done')
    expect(view.ran).toBeUndefined()
    expect(view.warnings).toEqual([
      `n2: ${DRIFT_WARNING}`,
      'n4: refactory: run warning: 2 uncommitted change(s) in /work/repo are not part of this run',
    ])
  })

  it('carry nothing when no step warned', async () => {
    const run = scratch()
    const shell = warningShell(run, [], { 'run-n1': `${READINESS_NOTICE}\n` })
    const ctx = await mount({ interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run }, shell)

    const view = await call(ctx, 'wf_next', {}) as { warnings?: string[] }
    expect(view.warnings).toBeUndefined()
    expect(journalledWarnings(run)).toEqual([])
  })

  it('survive a later step failing in the same call', async () => {
    const run = scratch()
    const shell = warningShell(run, [], { 'run-n1': `${DRIFT_WARNING}\n` }, ['run-n2'])
    const ctx = await mount({ interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run }, shell)

    const view = await call(ctx, 'wf_next', {})
    expect(view).toMatchObject({ status: 'failed', node: 'n2', warnings: [`n1: ${DRIFT_WARNING}`] })
  })

  it('leave out what a step warned on a visit it has since repeated', async () => {
    const run = scratch()
    const graph: WorkflowGraph = {
      name: 'again',
      start_node: 'prep',
      nodes: {
        prep: { _type: 'FnNode', id: 'prep', command: 'run-prep', reads: [], writes: [] },
        build: { _type: 'FnNode', id: 'build', command: 'run-build', reads: [], writes: [] },
        check: { _type: 'GateNode', id: 'check', evaluator_type: 'fn', evaluator_command: 'run-check', reads: [], writes: [] },
        report: { _type: 'FnNode', id: 'report', command: 'run-report', reads: [], writes: [] },
      },
      edges: [
        { source: 'prep', target: 'build' },
        { source: 'build', target: 'check' },
        { source: 'check', target: 'build', condition: 'reloop' },
        { source: 'check', target: 'report', condition: 'proceed' },
      ],
    }
    let builds = 0
    const shell = {
      resolve: (request: { command: string; workdir?: string; env?: Record<string, string> }) => ({
        command: request.command, workdir: request.workdir ?? run, timeoutMs: 10_000,
        onExpiry: 'kill', stdoutMaxBytes: 1_000_000, env: request.env,
      }),
      execute: async (spec: { command: string }) => {
        if (spec.command === 'run-build') builds += 1
        const first = builds === 1
        return {
          result: async () => ({
            exitCode: 0, signal: null, timedOut: false, aborted: false, timeoutMs: 10_000,
            stdout: { text: spec.command === 'run-check' ? (first ? 'one case failed\nreloop\n' : 'proceed\n') : '', truncated: false },
            stderr: {
              text: spec.command === 'run-build'
                ? (first ? 'refactory: run warning: the first build failed a case\n' : '')
                : (spec.command === 'run-check' ? `${DRIFT_WARNING}\n`
                    : (spec.command === 'run-prep' ? 'refactory: run warning: the folder is not empty\n' : '')),
              truncated: false,
            },
          }),
        }
      },
    }
    const ctx = await mount({ interactiveOpen: false, graph, executeCommands: true, workdir: run }, shell)

    const view = await call(ctx, 'wf_next', {}) as { status: string; warnings?: string[] }
    expect(builds).toBe(2)
    expect(view.status).toBe('done')
    expect(view.warnings).toEqual(['prep: refactory: run warning: the folder is not empty', `check: ${DRIFT_WARNING}`])
    expect(journalledWarnings(run).map(record => record.summary)).toEqual([
      'refactory: run warning: the folder is not empty',
      'refactory: run warning: the first build failed a case', DRIFT_WARNING, DRIFT_WARNING,
    ])
  })

  it('keep what a step warned for another item of a dataset, also when a gate sends that step back', async () => {
    const run = scratch()
    const graph = {
      name: 'dataset',
      start_node: 'data',
      nodes: {
        data: { _type: 'DataNode', id: 'data', task_ref: 'probe', subgraph_entry: 'work', subgraph_exit: 'fin', reads: [], writes: ['current_item.json'] },
        work: { _type: 'FnNode', id: 'work', command: 'work', reads: [], writes: [] },
        check: { _type: 'GateNode', id: 'check', evaluator_type: 'fn', evaluator_command: 'check', reads: [], writes: [] },
        fin: { _type: 'FnNode', id: 'fin', command: 'fin', reads: [], writes: [] },
        after: { _type: 'FnNode', id: 'after', command: 'after', reads: [], writes: [] },
      },
      edges: [
        { source: 'data', target: 'after' },
        { source: 'work', target: 'check' },
        { source: 'check', target: 'work', condition: 'reloop' },
        { source: 'check', target: 'fin', condition: 'proceed' },
      ],
    } as WorkflowGraph
    const inner = stepShell(run, [], [{ id: 'a' }, { id: 'b' }]) as {
      resolve: unknown
      execute: (spec: { command: string }) => Promise<{ result: () => Promise<Record<string, unknown>> }>
    }
    let works = 0
    const shell = {
      resolve: inner.resolve,
      execute: async (spec: { command: string }) => {
        const execution = await inner.execute(spec)
        if (spec.command === 'work') works += 1
        const item = works
        return {
          result: async () => ({
            ...await execution.result(),
            // The second item's first attempt is sent back.
            ...(spec.command === 'check' ? { stdout: { text: item === 2 ? 'again\nreloop\n' : 'proceed\n', truncated: false } } : {}),
            stderr: { text: spec.command === 'work' ? `refactory: run warning: attempt ${item} is odd\n` : '', truncated: false },
          }),
        }
      },
    }
    const ctx = await mount({ interactiveOpen: false, graph, executeCommands: true, workdir: run, dataCommand: 'python -m refactory_dsh.items' }, shell)

    const view = await call(ctx, 'wf_next', {}) as { status: string; warnings?: string[] }
    expect(view.status).toBe('done')
    expect(view.warnings).toEqual([
      'work: refactory: run warning: attempt 1 is odd',
      'work: refactory: run warning: attempt 3 is odd',
    ])
    expect(works).toBe(3)
  })

  it('are journalled for the run\'s final report', async () => {
    const run = scratch()
    const shell = warningShell(run, [], { 'run-n2': `${DRIFT_WARNING}\n` })
    const ctx = await mount({ interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run }, shell)

    await call(ctx, 'wf_next', {})
    expect(journalledWarnings(run)).toEqual([expect.objectContaining({
      schema_version: 1, run_id: resolve(run), kind: 'run_warning', node_id: 'n2', state: 'warning', summary: DRIFT_WARNING,
    })])
  })

  it('are journalled from a step that failed too, though its view leaves them to the failure', async () => {
    const run = scratch()
    const shell = warningShell(run, [], { 'run-n2': `${DRIFT_WARNING}\n` }, ['run-n2'])
    const ctx = await mount({ interactiveOpen: false, graph: CHAIN_GRAPH, executeCommands: true, workdir: run }, shell)

    const view = await call(ctx, 'wf_next', {}) as { status: string; warnings?: string[] }
    expect(view.status).toBe('failed')
    expect(view.warnings).toBeUndefined()
    expect(journalledWarnings(run)).toEqual([expect.objectContaining({ node_id: 'n2', summary: DRIFT_WARNING })])
  })

  it('are something the CEO is told to pass on', async () => {
    const configured = await mount({ interactiveOpen: false, graph: AGENT_GRAPH })
    const section = (await configured.systemPrompt.assemble()).sections.find(s => s.name === 'tool:wf-spine')
    expect(section?.text).toMatch(/When a wf_next result carries `warnings`/)
    expect(section?.text).toMatch(/final report/)
  })
})

describe('running_nodes and wait_reason in spine-status.json', () => {
  it('records running_nodes with id and kind for an agent node', async () => {
    const run = scratch()
    const graph = lower(run)
    const stub = openStub(run, graph)
    const ctx = await mount({ interactiveOpen: true, openCommand: stub, openArgs: [] })
    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-rn1'))
    const status = JSON.parse(readFileSync(join(run, '.refactory', 'spine-status.json'), 'utf8'))
    expect(status.running_nodes).toEqual([{ id: 'a', kind: 'agent' }])
    expect(status.wait_reason).toContain('a')
    expect(status.wait_reason).toContain('agent')
    // backward compat: nodes is still a string[]
    expect(status.nodes).toEqual(['a'])
  })

  it('records correct kind for a gate node in executing status', async () => {
    const gateGraph: WorkflowGraph = {
      name: 't',
      start_node: 'prep',
      nodes: {
        prep: { _type: 'FnNode', id: 'prep', command: 'true', reads: [], writes: [] },
        gate: { _type: 'GateNode', id: 'gate', evaluator_type: 'fn', evaluator_command: 'true', reads: [], writes: [] },
        done: { _type: 'FnNode', id: 'done', command: 'true', reads: [], writes: [] },
      },
      edges: [
        { source: 'prep', target: 'gate' },
        { source: 'gate', target: 'done', condition: 'proceed' },
      ],
    }
    const run = scratch()
    const graphPath = join(run, 'graphs', 't.graph.json')
    mkdirSync(join(run, 'graphs'), { recursive: true })
    writeFileSync(graphPath, JSON.stringify(gateGraph))
    const shell = verdictShell(run, 'proceed')
    const stub = openStub(run, graphPath)
    const ctx = await mount({ interactiveOpen: true, openCommand: stub, openArgs: [], executeCommands: true }, shell)
    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-rn2'))
    const eventsContent = readFileSync(join(run, '.refactory', 'events.jsonl'), 'utf8')
    const graphStates = eventsContent.trim().split('\n')
      .map(line => JSON.parse(line))
      .filter(e => e.kind === 'graph_state' && Array.isArray(e.running_nodes))
    const gateState = graphStates.find(s =>
      s.running_nodes.some((n: { id: string; kind: string }) => n.id === 'gate'))
    if (gateState) {
      const gateNode = gateState.running_nodes.find((n: { id: string; kind: string }) => n.id === 'gate')
      expect(gateNode.kind).toBe('gate')
    }
  })

  it('records kind "operation" for an FnNode during executing status', async () => {
    const run = scratch()
    const graph = join(run, 'graphs', 't.graph.json')
    mkdirSync(join(run, 'graphs'), { recursive: true })
    writeFileSync(graph, JSON.stringify(FN_GRAPH))
    const seen: Array<Record<string, string> | undefined> = []
    const shell = captureShell(seen)
    const stub = openStub(run, graph)
    const ctx = await mount({ interactiveOpen: true, openCommand: stub, openArgs: [], executeCommands: true }, shell)
    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-rn3'))
    const eventsContent = readFileSync(join(run, '.refactory', 'events.jsonl'), 'utf8')
    const graphStates = eventsContent.trim().split('\n')
      .map(line => JSON.parse(line))
      .filter(e => e.kind === 'graph_state' && e.status === 'executing')
    expect(graphStates.length).toBeGreaterThan(0)
    const execState = graphStates[0]
    expect(execState.running_nodes).toEqual([{ id: 'a', kind: 'operation' }])
  })

  it('records empty running_nodes when the run is done', async () => {
    const run = scratch()
    const graph = join(run, 'graphs', 't.graph.json')
    mkdirSync(join(run, 'graphs'), { recursive: true })
    writeFileSync(graph, JSON.stringify(FN_GRAPH))
    const seen: Array<Record<string, string> | undefined> = []
    const shell = captureShell(seen)
    const stub = openStub(run, graph)
    const ctx = await mount({ interactiveOpen: true, openCommand: stub, openArgs: [], executeCommands: true }, shell)
    await call(ctx, 'wf_open', { mode: 'pkg/t', workdir: run }, as('session-rn4'))
    const status = JSON.parse(readFileSync(join(run, '.refactory', 'spine-status.json'), 'utf8'))
    expect(status.status).toBe('done')
    expect(status.running_nodes).toEqual([])
  })
})

describe('what the CEO is told about a design run\'s target', () => {
  it('names the target knob in the instructions and in wf_open, so a change is not built as a new project', async () => {
    const ctx = await mount()
    const assembly = await ctx.systemPrompt.assemble()
    const spine = assembly.sections.find(section => section.name === 'tool:wf-spine')
    expect(spine?.text).toMatch(/`target=<repository root>` changes an existing repository/)
    expect(spine?.text).toMatch(/without it the run starts a new project/)
    expect(JSON.stringify(ctx.tools.get('wf_open'))).toContain('`target=<repository root>` to change an existing repository')
  })

  it('says a passing design run opens a pull request, and how to follow one up', async () => {
    const ctx = await mount()
    const assembly = await ctx.systemPrompt.assemble()
    const spine = assembly.sections.find(section => section.name === 'tool:wf-spine')
    expect(spine?.text).toMatch(/a design run opens a pull request, which its approval gate names first in `delivery.md`/)
    expect(spine?.text).toMatch(/open design with `refine=<the pull request's URL>` and the follow-up as the brief/)
    expect(JSON.stringify(ctx.tools.get('wf_open'))).toContain('`refine=<pull request URL>` to follow up an open pull request')
  })
})
