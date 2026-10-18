# Guard-by-guard audit: Downgrade.tla actions vs the implementation

Date: 2026-10-05. Auditor: the model/campaign session, at the
maintainer's request after F22. Method: every model action's enabling
condition and effect diffed against the implementation's accepted-state
asserts, call-site preconditions, and state updates, on master HEAD
cc782b06d4 (with the staged F22 fix). Verdict classes:
MATCH (guard and effect correspond), EQUIV (same outcome via a
different mechanism), DEFENSIVE (impl handles a case the model argues
unreachable), ARTIFACT (model-only verification machinery),
INTERFACE (audited at the DC boundary only), DIVERGENCE (real
mismatch; action taken).

| Model action | Impl counterpart | Verdict |
|---|---|---|
| CanDowngradeL | can_downgrade + ValidDCC override (level refs == 0, AtLevel, registration gate) | MATCH |
| TryRound | can_delete -> check_for_downgrade self-check; parts={} commit + inline V->G chain = perform_downgrade -> can_delete chain; packed-refs wait = has_packed_references assert branch | MATCH |
| Pack | pack_global_ref / record_valid_stamp | DIVERGENCE -> F22, FIXED (PendingStampPack bisect; staged escrow resolution) |
| AcquireLocal | check_global_and_increment / check_valid_and_increment fast paths; post-F23 also add_gc/valid_reference slow paths + DEBUG_GC add internals + acquire direct-add branches | MATCH (Q-VAL-MINT closed; guard widened to impl literal, identical state counts). F23 re-audit (2026-10-17): the pending-state disjunct is now BareAddAtPending-gated (impl routes adds-at-pending through acquire, matching the FALSE setting); the arm term is impl-faithful at the zero-crossing (refs = 0) because covered adds take the lock-free fast path -- soundness of the narrower arm: every mid-hold flag clear is a not-ready vote, which forces ownership transfer onto the voter (see FINDINGS F23) |
| AcqStart | acquire_global / acquire_valid pending-state chase to downgrade_owner | MATCH |
| Spawn / RecvSpawn / RecvUnpin | covered-by-handle sends (send_node valid flag, Option A: counted + pre-registered, pin on the covering node) | INTERFACE: DC-boundary fields match (birth at stamp level, registration, restart nudge, pin release); the region-tree send sites were adjudicated by the Sept CoveredByHandle bisect + ProbeSuccessTree probes and were NOT re-read in this audit |
| DropRef | remove_*_reference -> can_delete (restart drain: parked flag -> RestartMsg to owner at refs==0, kept as veto while a round aggregates) | MATCH |
| Collect | LOCAL -> DELETED deletion + unregistration | MATCH at boundary (resource-reference layer below LOCAL is a declared model boundary, not modeled) |
| RecvRef | add_gc/valid_reference + unpack_global/valid_ref pairs | MATCH (promotion-on-add = wasPend rollback; notify/park conditions line-for-line incl. FlagVeto mid-round park; F22 resurrection branch now modeled under the toggle) |
| RecvReg | DistributedRemoteRegistration::handle + update_remote_instances | MATCH (hairy first-registration transfer + UpdMsg, F16 clock bump, mid-round poison = notready_owner, registration nudge) |
| RecvRegResp | process_registration_response | MATCH at RegRespOwnership FALSE (clock fold + gate release only; TRUE is the retracted F21 payload) |
| RecvReqBody | process_downgrade_request + check_for_downgrade | MATCH (version-gated adoption, RC-narrowed catch-up asserting PENDING_GLOBAL, ReqLevelMatch assert, vote guard incl. clk <= rid causality + flag veto + registration gate as a non-blocking enabling condition, relay fan-out) |
| RecvResp | process_downgrade_response | MATCH (nrdy/tally aggregation, decision guard incl. causal check and veto, transfer with version mint + UpdMsg + restart handoff of the parked veto, retry iff causality-or-veto, relay re-check at aggregation) |
| RecvSucc | process_downgrade_success | DIVERGENCE, ALIGNED: the model's ReceiptChecks success rule (voted = rid at the pending state) modeled a receipt the impl never implemented -- the impl message carries no round id and applies at live-or-pending unconditionally. Sound by commit monotonicity (a level commits at most once; F17 requires live-state application). Model changed to the impl rule; ReceiptChecks now gates only the request-side catch-up (which the impl DOES implement). Re-verification: full small matrix + BisectReceiptChecks (must still violate via the catch-up side) + BisectF22 |
| RecvUpd | DowngradeUpdate handler (find_or_park = in-bag deferral) + process_downgrade_update(_message) | MATCH (version gate, rollV/commitV/rollG trio incl. vdied on commitV, TryRound continuation as new owner) |
| RecvRestart | DowngradeRestart handler + check_for_downgrade_restart | MATCH (dead drop, version-gated forward re-tagged with own version, park-as-veto while aggregating, refs>0 drop with DropRef wakeup, transfer + UpdMsg, self TryRound); registration-gate case is EQUIV (impl parks the flag and drains at the reg-ack; the model drops and relies on RecvRegResp's TryRound continuation -- same wakeup, different carrier) |
| RecvAcq / RecvDeny / RecvFail / AbandonAcq | find_or_park_remote_acquire + process_remote_{global,valid}_acquire + requester single-shot | MATCH in "final" mode (park-on-entry, responder forwards, genuine denies, DenyCatchUp = the staged F22 catch-up); "requester"/"hybrid"/"park" arms and RecvFail/AbandonAcq are ARTIFACTs of the Sept design comparison, not impl |
| DropStaleUpd | (none -- the F21 probe was never shipped) | ARTIFACT, dead at design-of-record settings (guard needs a stale update parked at a dead DID, impossible at RegRespOwnership FALSE); cleanup optional |
| Recv/ProgressNext/CreateNext, budgets, lastR (RoundTagging FALSE), gen numbering, hop counts | scheduling/bounding machinery | ARTIFACT |

Defensive-only impl cases the model omits (argued unreachable, kept as
asserts/handling in code): round-start serialization from a pending
state (current_state + 1 in check_for_downgrade -- owner-pending is
excluded by rollback-on-adoption); the not-ready answer after the
catch-up's perform_downgrade window in process_downgrade_request (an
atomicity seam the model's atomic actions cannot have).

Standing assumptions OUTSIDE this audit's scope (the trusted base):
the two maintainer-ruled caller contracts (pending valid-pack pinning;
find_or_request liveness), per-channel FIFO (static_asserts pin the
three order-dependent kinds to REFERENCE), budget-bounded tree-scope
liveness, symmetry reduction, TLC itself, and the resource-reference
layer below LOCAL.
