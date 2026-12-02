/**
 * The review round with one judge (C62), on the spine, as Python lowers design and create.
 *
 * The review fork runs the code reviewer (which also runs the artifact), the QA director,
 * the advisory verifier and the binding check. After the probe rerun, the synthesis and
 * the correction audit, the one judge (`overwatch`) decides; its read gate asks it alone
 * again (`reread`), and `gate_judges` sends the builder back once (`reloop`) or goes on to
 * the report.
 */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { Spine, validateGraph } from '../src/spine.ts'
import type { NodeView } from '../src/spine.ts'
import type { WorkflowGraph } from '../src/types.ts'
import { createGraph, designGraph } from './graph-shapes.ts'
import { driveToEnd } from './shape-driver.ts'
import type { GatePolicy } from './shape-driver.ts'
import { checkCompletedOncePerVisit, checkJoinAfterBranches, checkNoDueDrop } from './invariants.ts'

const snapshot = (name: string): WorkflowGraph => JSON.parse(readFileSync(join(
  __dirname, '..', '..', '..', '..', 'refactory', 'tests', 'lowering_snapshots', `${name}.graph.json`), 'utf8',
)) as WorkflowGraph

const modes = [
  { name: 'design', graph: snapshot('default_pack-design') },
  { name: 'create', graph: snapshot('default_pack-create') },
]

/** Drive a spine from `audit_corrections` with `verdicts` for each gate, completing the
 *  first due node each step; stop once the build loop leaves the judging. */
function fromTheAudit(graph: WorkflowGraph, verdicts: (gate: string, count: number) => string) {
  const spine = new Spine({ ...graph, start_node: 'audit_corrections' })
  const seen: string[][] = []
  const counts: Record<string, number> = {}
  for (let step = 0; step < 50; step++) {
    const next = spine.next()
    if (next.status !== 'ready') break
    const due = next.nodes.map(node => node.id)
    seen.push(due)
    if (due.some(id => ['report', 'pick_corrections'].includes(id))) break
    const id = due[0]!
    if (graph.nodes[id]?._type === 'GateNode') {
      counts[id] = (counts[id] ?? 0) + 1
      spine.verdict(id, verdicts(id, counts[id]!))
    } else {
      spine.complete(id)
    }
  }
  return seen.flat()
}

describe.each(modes)('$name: one judge', ({ graph }) => {
  it('validates', () => {
    expect(validateGraph(graph)).toEqual([])
  })

  it('wires the review fork, the judge, its read gate and the gate', () => {
    const fork = graph.nodes.fork_qa
    expect(fork?.targets).toEqual(['code_reviewer', 'qa_director', 'verifier', 'check'])
    expect(fork?.optional_targets).toEqual(['verifier'])
    expect(graph.nodes.join_qa?.sources).toEqual(['check', 'code_reviewer', 'qa_director', 'verifier'])
    const out = (id: string) => graph.edges.filter(edge => edge.source === id)
      .map(edge => [edge.condition ?? null, edge.target])
    expect(out('audit_corrections')).toEqual([[null, 'overwatch']])
    expect(out('overwatch')).toEqual([[null, 'read_overwatch']])
    expect(out('read_overwatch')).toEqual(expect.arrayContaining([['reread', 'overwatch'], ['proceed', 'gate_judges']]))
    expect(out('gate_judges')).toEqual(expect.arrayContaining([['reloop', 'pick_corrections'], ['proceed', 'report']]))
    for (const id of ['qa_judge', 'read_qa_judge', 'fork_judges', 'join_judges', 'health_checker',
      'early_asks_check', 'gate_qa', 'gate_overwatch', 'qa_director_rerun']) {
      expect(graph.nodes[id]).toBeUndefined()
    }
  })

  it('runs the judge once and its gate after it', () => {
    expect(fromTheAudit(graph, () => 'proceed')).toEqual(
      ['audit_corrections', 'overwatch', 'read_overwatch', 'gate_judges', 'report'])
  })

  it('rereads the judge alone', () => {
    const ran = fromTheAudit(graph, (gate, count) => gate === 'read_overwatch' && count === 1 ? 'reread' : 'proceed')
    expect(ran).toEqual(['audit_corrections', 'overwatch', 'read_overwatch', 'overwatch',
      'read_overwatch', 'gate_judges', 'report'])
  })

  it('sends the builder back once from the gate', () => {
    const ran = fromTheAudit(graph, gate => gate === 'gate_judges' ? 'reloop' : 'proceed')
    expect(ran.at(-1)).toBe('pick_corrections')
    expect(ran.filter(id => id === 'gate_judges')).toHaveLength(1)
  })
})

describe.each([designGraph, createGraph])('$name: invariants with a judge reread', shape => {
  const rereadOnce = (): GatePolicy => {
    const counts: Record<string, number> = {}
    return (gate: string): string => {
      counts[gate] = (counts[gate] ?? 0) + 1
      if (gate === 'read_overwatch') return counts[gate] === 1 ? 'reread' : 'proceed'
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
      // gate_judges reloops once, so two judging rounds; the first rereads the judge once.
      expect(done.filter(id => id === 'gate_judges')).toHaveLength(2)
      expect(done.filter(id => id === 'overwatch')).toHaveLength(3)
      expect(done.filter(id => id === 'read_overwatch')).toHaveLength(3)
    })
  }
})
