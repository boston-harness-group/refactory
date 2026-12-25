/** Whether a tool call's `sandbox_permissions` asks for nothing: the mode the call already has.
 *
 * DSH's bash tool advertises `sandbox_permissions` (with `justification`) wherever a sandbox
 * confines it, and treats a request for the call's own standing mode as no request at all
 * (`approveEscalation` returns that mode without asking). Some models send it on every call
 * -- gpt-6.2-astra asks for `workspace-write` in a `workspace-write` step before each command
 * -- and give up when the call is refused. Refactory's guards refuse wider access; this lets
 * them tell a real request for it from one that changes nothing.
 *
 * The standing mode is resolved for the call as the bash tool resolves it (DSH's
 * `sandboxPolicy` service, with the call's session). Without that service, or when it cannot
 * resolve the call, the answer is no: the guard refuses as before.
 */
export function asksNoWiderAccess(ctx, exec) {
  const asked = exec.arguments?.sandbox_permissions
  if (typeof asked !== 'string') return false
  let standing
  try {
    const policy = ctx.get('sandboxPolicy')
    standing = policy?.resolve(exec.agent === undefined ? {} : { session: exec.agent.session })?.mode
  } catch {
    return false
  }
  return typeof standing === 'string' && asked === standing
}

/** The arguments that only ask for a sandbox mode. */
export const ESCALATION_ARGUMENTS = ['sandbox_permissions', 'justification']
