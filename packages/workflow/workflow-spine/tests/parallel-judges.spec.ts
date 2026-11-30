/**
 * The two judges in parallel (C52), on the spine, as Python lowers design and create.
 *
 * After the probe rerun, the synthesis and the correction audit, `fork_judges` starts the
 * QA judge and the overwatch at once. Each branch ends in its read gate, whose `reread`
 * asks that judge alone again; `gate_judges` runs once both branches are done, and sends
 * the builder back once (`reloop`) or goes on to the report.
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { Spine, validateGraph } from '../src/spine.ts'
import type { WorkflowGraph } from '../src/types.ts'
import type { NodeView } from '../src/spine.ts'
import { createGraph, designGraph } from './graph-shapes.ts'
import { driveToEnd } from './shape-driver.ts'
import type { GatePolicy } from './shape-driver.ts'
import { checkCompletedOncePerVisit, checkJoinAfterBranches, checkNoDueDrop } from './invariants.ts'

const snapshot = (name: string): WorkflowGraph => JSON.parse(readFileSync(join(
  __dirname, '..', '..', '..', '..', 'refactory', 'tests', 'lowering_snapshots', `${name}.graph.json`), 'utf8',
)) as WorkflowGraph

const modes = [
  { name: 'design', graph: snapshot('default_pack-design'), shape: designGraph },
  { name: 'create', graph: snapshot('default_pack-create'), shape: createGraph },
]

/** Drive a spine from `fork_judges` with `verdicts` for each gate, completing the first
 *  due node `order` picks each step; stop once the build loop leaves the judging. */
function fromTheFork(graph: WorkflowGraph, verdicts: (gate: string, count: number) => string,
  order: (due: string[]) => string[] = due => due) {
  const moved = new Spine({ ...graph, start_node: 'fork_judges' })
  const seen: string[][] = []
  const counts: Record<string, number> = {}
  for (let step = 0; step < 50; step++) {
    const next = moved.next()
    if (next.status !== 'ready') break
    const due = next.nodes.map(node => node.id)
    seen.push(due)
    if (due.some(id => ['report', 'pick_corrections'].includes(id))) break
    const id = order(due)[0]!
    if (graph.nodes[id]?._type === 'GateNode') {
      counts[id] = (counts[id] ?? 0) + 1
      moved.verdict(id, verdicts(id, counts[id]!))
    } else {
      moved.complete(id)
    }
  }
  return seen
}

describe.each(modes)('$name: the judges in parallel', ({ graph }) => {
  it('validates', () => {
    expect(validateGraph(graph)).toEqual([])
  })

  it('wires the fork, the read gates and the one gate', () => {
    const fork = graph.nodes.fork_judges
    expect(fork?._type).toBe('ForkNode')
    expect(fork?.targets).toEqual(['qa_judge', 'overwatch'])
    expect(graph.nodes.join_judges?.sources).toEqual(['read_qa_judge', 'read_overwatch'])
    const out = (id: string) => graph.edges.filter(edge => edge.source === id)
      .map(edge => [edge.condition ?? null, edge.target])
    expect(out('audit_corrections')).toEqual([[null, 'fork_judges']])
    expect(out('read_qa_judge')).toEqual(expect.arrayContaining([['reread', 'qa_judge'], ['proceed', 'join_judges']]))
    expect(out('read_overwatch')).toEqual(expect.arrayContaining([['reread', 'overwatch'], ['proceed', 'join_judges']]))
    expect(out('gate_judges')).toEqual(expect.arrayContaining([['reloop', 'pick_corrections'], ['proceed', 'report']]))
    // The old serial chain and the coverage re-run are gone.
    for (const id of ['gate_qa', 'gate_overwatch', 'qa_director_rerun']) expect(graph.nodes[id]).toBeUndefined()
  })

  it('starts both judges at once, and the gate only once both are read', () => {
    const seen = fromTheFork(graph, () => 'proceed')
    expect(seen[0]).toEqual(['fork_judges'])
    expect(seen[1]).toEqual(expect.arrayContaining(['qa_judge', 'overwatch']))
    const gateAt = seen.findIndex(due => due.includes('gate_judges'))
    expect(gateAt).toBeGreaterThan(0)
    // Until both read gates are done, gate_judges is never due.
    for (const due of seen.slice(0, gateAt)) expect(due).not.toContain('gate_judges')
    expect(seen.at(-1)).toContain('report')
  })

  it('rereads one judge alone, without running the other again', () => {
    const ran: string[] = []
    const seen = fromTheFork(graph, (gate, count) => gate === 'read_qa_judge' && count === 1 ? 'reread' : 'proceed',
      due => {
        // The overwatch's branch finishes first, then the QA judge is read and asked again.
        const pick = due.find(id => ['overwatch', 'read_overwatch'].includes(id)) ?? due[0]!
        ran.push(pick)
        return [pick]
      })
    expect(ran.filter(id => id === 'qa_judge')).toHaveLength(2)
    expect(ran.filter(id => id === 'overwatch')).toHaveLength(1)
    expect(ran.filter(id => id === 'read_overwatch')).toHaveLength(1)
    expect(seen.at(-1)).toContain('report')
  })

  it('sends the builder back once from the one gate', () => {
    const seen = fromTheFork(graph, gate => gate === 'gate_judges' ? 'reloop' : 'proceed')
    expect(seen.at(-1)).toContain('pick_corrections')
    expect(seen.flat().filter(id => id === 'gate_judges')).toHaveLength(1)
  })
})

describe.each([designGraph, createGraph])('$name: invariants with a reread inside a judge branch', shape => {
  const rereadOnce = (): GatePolicy => {
    const counts: Record<string, number> = {}
    return (gate: string): string => {
      counts[gate] = (counts[gate] ?? 0) + 1
      if (gate === 'read_qa_judge' || gate === 'read_overwatch') return counts[gate] === 1 ? 'reread' : 'proceed'
      if (shape.fixedVerdicts[gate] !== undefined) return shape.fixedVerdicts[gate]!
      if (shape.gatesWithReloop.includes(gate) && counts[gate] === 1) return 'reloop'
      return 'proceed'
    }
  }

  for (const flip of [false, true]) {
    it(flip ? 'last due first' : 'first due first', () => {
      const orderFn = (due: NodeView[]): NodeView[] => (flip ? [...due].reverse() : due)
      const result = driveToEnd(shape.graph, shape, { gatePolicy: rereadOnce(), orderFn })
      checkCompletedOncePerVisit(result)
      checkJoinAfterBranches(result)
      checkNoDueDrop(result)
      const done = result.completedOrder
      // gate_judges reloops once, so two judging rounds; the first rereads each judge once.
      expect(done.filter(id => id === 'gate_judges')).toHaveLength(2)
      expect(done.filter(id => id === 'qa_judge')).toHaveLength(3)
      expect(done.filter(id => id === 'overwatch')).toHaveLength(3)
      expect(done.filter(id => id === 'read_qa_judge')).toHaveLength(3)
    })
  }
})
