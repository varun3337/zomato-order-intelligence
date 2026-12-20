# Engineering decisions

### Decision 1 — Use the checkout inputs embedded in each pipeline

**Context.** Realised prep time and rider workload may arrive after checkout. Restaurant counts can change between batches.

**Decision.** Use the Part B input list, fetch catalogue attributes inside the saved transformer and check the original frequency dictionary before release.

**Consequence.** A new catalogue requires deliberate revalidation. A live request cannot change its own restaurant frequency.

### Decision 2 — Fix the operating point before serving

**Context.** The cost of missing a cancellation exceeds the cost of an unnecessary confirmation. A default score cutoff ignores that distinction.

**Decision.** Use the stored out-of-fold cost minimum. Reserve calls for the first higher training cutoff that leaves at most one quarter of the flagged volume. This capacity limit is a planning assumption.

**Consequence.** The operations lead must verify staffing and the actual price of each contact channel. Measure outcomes before treating estimated savings as realised.

### Decision 3 — Minimise prediction logs

**Context.** A free-text question or customer reference could expose personal information.

**Decision.** Allow only operational fields. Record a response disposition for support and a numeric outcome for checkout. Keep prediction files local and omit identifiers.

**Consequence.** Engineers can inspect slow requests and score distributions. Investigating a specific dispute needs a separate, access-controlled support process.

### Decision 4 — Refuse when the policy store is missing

**Context.** The local Chroma store is rebuilt from source after cloning. It is absent from a plain container image.

**Decision.** Allow checkout to start and return the standard support refusal until the index is ready. Show readiness in `GET /info`.

**Consequence.** The health route signals a live service. Check the support readiness field and test a policy question before opening support traffic.

## Risk register

| Risk | Signal | Response | Owner |
| --- | --- | --- | --- |
| Delayed deliveries after a mix change | High distance PSI and rising error | Verify units and revalidate before retraining | ML engineer |
| Too many calls in one city | Low selection ratio or large recall gap | Sample outcomes and review capacity with local teams | Operations lead |
| Incorrect refund advice | Low human accuracy or missing policy | Route uncertain cases to staff and check the source | Support lead |
| Personal data in telemetry | Unexpected fields or free text | Stop collection, restrict access and investigate | Service owner |
| Model and catalogue mismatch | Fingerprint or width check fails | Block promotion and restore the matching bundle | Release owner |
